"""Which chat model writes and reviews scripts, and how a Groq rate limit is waited out.

No network: the real ChatGroq / ChatOllama classes are built, but their transport is mocked.
"""

import json
import unittest
from unittest.mock import patch

import httpx
from groq import RateLimitError
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from core.fact_check import FactChecker
from core.script_model import DialogueLine, DialogueScript
from providers.llm import factory

SCRIPT = DialogueScript("Binary search", ["rex", "otto"], "T",
                        [DialogueLine("rex", "confused", "Is it fast?"),
                         DialogueLine("otto", "proud", "Yes, it works on any unsorted list.")])


def _settings(**overrides):
    values = dict(LLM_PROVIDER="ollama", GROQ_API_KEY="test-key", GROQ_MODEL_NAME="openai/gpt-oss-120b",
                  OLLAMA_BASE_URL="http://localhost:11434", OLLAMA_MODEL_NAME="qwen3:14b",
                  OLLAMA_CONTEXT_TOKENS=12288, OLLAMA_MAX_REPLY_TOKENS=4096, OLLAMA_KEEP_ALIVE="10m",
                  OLLAMA_TOP_P=None, OLLAMA_TOP_K=None, OLLAMA_REPEAT_PENALTY=None,
                  SCRIPT_TEMPERATURE=0.8, THINKING_REPLY_TOKENS=8192)
    values.update(overrides)
    return patch.object(factory, "settings", type("Settings", (), values)())


def _rate_limit() -> RateLimitError:
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    return RateLimitError("Rate limit reached. Please try again in 2.5s.", response=response, body=None)


def _json_answer(answer: dict) -> ChatResult:
    """What Groq sends back in JSON-schema mode: the answer as JSON text."""
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(answer)))])


class RoutingTests(unittest.TestCase):

    def test_ollama_is_the_default_and_thinks_only_when_asked(self):
        with _settings():
            writer, reviewer = factory.chat_model(), factory.chat_model(temperature=0.2, thinking=True)
        self.assertIsInstance(writer, ChatOllama)
        self.assertEqual((writer.model, writer.reasoning), ("qwen3:14b", False))
        self.assertEqual((reviewer.reasoning, reviewer.temperature), (True, 0.2))

    def test_sampling_is_the_models_own_unless_pinned(self):
        with _settings():
            own = factory.chat_model()
        with _settings(OLLAMA_TOP_P=0.8, OLLAMA_TOP_K=20, OLLAMA_REPEAT_PENALTY=1.05):
            pinned = factory.chat_model(thinking=True)
        self.assertEqual((own.top_p, own.top_k, own.repeat_penalty), (None, None, None))
        self.assertEqual((pinned.top_p, pinned.top_k, pinned.repeat_penalty, pinned.num_predict), (0.8, 20, 1.05, 8192))

    def test_groq_when_configured(self):
        with _settings(LLM_PROVIDER="groq"):
            reviewer = factory.chat_model(temperature=0.2, thinking=True)
        self.assertIsInstance(reviewer, ChatGroq)
        self.assertEqual(reviewer.model_name, "openai/gpt-oss-120b")
        self.assertEqual(reviewer.reasoning_effort, "medium")

    def test_only_the_local_model_is_unloaded_from_the_gpu(self):
        with _settings(LLM_PROVIDER="groq"), patch("requests.post") as post:
            factory.release_llm()
        post.assert_not_called()
        with _settings(), patch("requests.post") as post:
            factory.release_llm()
        self.assertEqual(post.call_args.kwargs["json"]["keep_alive"], 0)


class GroqRetryTests(unittest.TestCase):

    def test_a_rate_limited_fact_check_waits_and_then_reads_the_structured_verdict(self):
        replies = [_rate_limit(), _json_answer({"findings": [
            {"place": "LINE", "number": 2, "wrong": "works on unsorted lists", "correct": "needs sorted data"}]})]

        def transport(*args, **kwargs):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        waits = []
        with _settings(LLM_PROVIDER="groq"):
            llm = factory.chat_model(temperature=0.2, thinking=True)
        with patch.object(ChatGroq, "_generate", side_effect=transport), \
                patch("providers.llm.retry.time.sleep", side_effect=waits.append):
            notes = FactChecker(llm).find_problems(SCRIPT)
        self.assertEqual(notes, ["Fact check — LINE 2: works on unsorted lists -> needs sorted data"])
        self.assertEqual(waits, [3.5])          # the provider's hint, plus a second

    def test_nothing_wrong_is_an_empty_verdict_not_a_failure(self):
        with _settings(LLM_PROVIDER="groq"):
            llm = factory.chat_model(temperature=0.2, thinking=True)
        with patch.object(ChatGroq, "_generate", return_value=_json_answer({"findings": []})) as transport:
            self.assertEqual(FactChecker(llm).find_problems(SCRIPT), [])
        response_format = transport.call_args.kwargs["response_format"]
        self.assertEqual((response_format["type"], response_format["json_schema"]["strict"]), ("json_schema", True))

    def test_the_strict_schema_requires_every_field_and_allows_no_others(self):
        from core.fact_check import FactCheckVerdict
        schema = factory.strict_json_schema(FactCheckVerdict)["json_schema"]["schema"]
        finding = schema["$defs"]["FactFinding"]
        self.assertEqual((schema["required"], schema["additionalProperties"]), (["findings"], False))
        self.assertEqual(sorted(finding["required"]), ["correct", "number", "place", "wrong"])
        self.assertFalse(finding["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
