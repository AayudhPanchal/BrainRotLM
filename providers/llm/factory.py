"""The chat model that writes scripts, checks facts and judges images: Ollama (local, the default) or Groq.

The local model shares a 6 GB GPU with the voice models,
so release_llm() unloads it from VRAM once the script and cards are done.
"""

import logging
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser

from config.settings import settings

log = logging.getLogger(__name__)


def chat_model(temperature: Optional[float] = None, thinking: bool = False) -> BaseChatModel:
    """The configured chat model. `thinking` lets it reason before answering: slower, but more careful,
    which is worth it for reviews (docs/DECISIONS.md, D17); the writer answers directly."""
    if temperature is None:
        temperature = settings.SCRIPT_TEMPERATURE
    if settings.LLM_PROVIDER == "groq":
        return _groq_model(temperature, thinking)
    return _ollama_model(temperature, thinking)


def _groq_model(temperature: float, thinking: bool) -> BaseChatModel:
    from langchain_groq import ChatGroq

    log.info(f"LLM: Groq {settings.GROQ_MODEL_NAME} (cloud)")
    reasoning = {"reasoning_effort": "medium" if thinking else "low"} if "gpt-oss" in settings.GROQ_MODEL_NAME else {}
    return ChatGroq(api_key=settings.GROQ_API_KEY, model=settings.GROQ_MODEL_NAME, temperature=temperature,
                    max_tokens=settings.THINKING_REPLY_TOKENS, **reasoning)


def _ollama_model(temperature: float, thinking: bool) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    log.info(f"LLM: Ollama {settings.OLLAMA_MODEL_NAME} at {settings.OLLAMA_BASE_URL}"
             + (" (thinking)" if thinking else ""))
    return ChatOllama(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_MODEL_NAME,
        temperature=temperature,
        reasoning=thinking,                   # the reasoning is kept out of the answer text
        num_ctx=settings.OLLAMA_CONTEXT_TOKENS,
        num_predict=settings.THINKING_REPLY_TOKENS if thinking else settings.OLLAMA_MAX_REPLY_TOKENS,
        top_p=settings.OLLAMA_TOP_P,              # None leaves each to the model's own setting
        top_k=settings.OLLAMA_TOP_K,
        repeat_penalty=settings.OLLAMA_REPEAT_PENALTY,
        keep_alive=settings.OLLAMA_KEEP_ALIVE,
    )


def structured(llm: BaseChatModel, schema):
    """`llm`, answering with an instance of the pydantic `schema` (for review verdicts).

    Ollama constrains its output to the JSON schema. Groq does so only in strict mode, which
    langchain-groq does not pass on: without it gpt-oss sometimes answered "No findings." as
    text, or echoed the schema itself, and the review was skipped (docs/DECISIONS.md, D47)."""
    from langchain_groq import ChatGroq

    if isinstance(llm, ChatGroq):
        return llm.bind(response_format=strict_json_schema(schema)) | PydanticOutputParser(pydantic_object=schema)
    return llm.with_structured_output(schema, method="json_schema")


def strict_json_schema(schema) -> dict:
    """An OpenAI-style strict response format: every field required, no other fields allowed."""
    json_schema = schema.model_json_schema()

    def close(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for child in node.values():
                close(child)
        elif isinstance(node, list):
            for child in node:
                close(child)

    close(json_schema)
    return {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": True}}


UNLOAD_WAIT_SECONDS = 30


def release_llm() -> None:
    """Unload the local model from memory (Ollama reloads it on the next request), and wait until Ollama
    reports it gone: Ollama frees the memory a few seconds after it answers, and the next stage checks
    how much is free (a check right after the request once saw 0.3 GB free, and 8.9 GB 14 s later)."""
    if settings.LLM_PROVIDER != "ollama":
        return
    import time

    import requests

    try:
        requests.post(f"{settings.OLLAMA_BASE_URL}/api/generate",
                      json={"model": settings.OLLAMA_MODEL_NAME, "keep_alive": 0}, timeout=30)
        for _ in range(UNLOAD_WAIT_SECONDS):
            loaded = requests.get(f"{settings.OLLAMA_BASE_URL}/api/ps", timeout=10).json().get("models", [])
            if not loaded:
                break
            time.sleep(1)
        log.info("LLM unloaded from the GPU")
    except requests.RequestException as e:
        log.debug(f"Could not unload the LLM ({e}); Ollama frees it after its keep-alive anyway")
