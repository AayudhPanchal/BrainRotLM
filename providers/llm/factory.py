"""Resolve the configured LLM provider."""

from typing import Optional

from config.settings import settings
from contracts.llm_contract import LLM


def get_llm_provider(temperature: Optional[float] = None) -> LLM:
    """Return an LLM provider.

    ``settings.LLM_PROVIDER`` wins if set; otherwise CLOUD -> Groq, LOCAL -> Ollama.
    """
    temperature = settings.SCRIPT_TEMPERATURE if temperature is None else temperature
    choice = settings.LLM_PROVIDER or ("groq" if settings.ENV == "CLOUD" else "ollama")
    if choice == "groq":
        from providers.llm.groq_llm import GroqLLMProvider
        return GroqLLMProvider(temperature=temperature)
    from providers.llm.ollama_llm import OllamaLLMProvider
    return OllamaLLMProvider(temperature=temperature)
