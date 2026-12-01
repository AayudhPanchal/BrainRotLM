"""Rate-limit handling for LLM calls (no network: a stub LLM raises 429s)."""

import unittest
from types import SimpleNamespace

from providers.llm.retry import LLMRateLimited, invoke_with_retry, retry_after_seconds

GROQ_429 = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model ... on tokens per day "
            "(TPD): Limit 200000, Used 194935, Requested 6252. Please try again in {wait}. Need more tokens?'}}")


class FlakyLLM:
    def __init__(self, failures, wait="20s"):
        self.failures, self.wait, self.calls = failures, wait, 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError(GROQ_429.replace("{wait}", self.wait))
        return SimpleNamespace(content="ok")


class RetryTests(unittest.TestCase):

    def test_parses_retry_after_hints(self):
        self.assertAlmostEqual(retry_after_seconds(RuntimeError("Please try again in 8m32.784s.")), 512.784, 3)
        self.assertEqual(retry_after_seconds(RuntimeError("try again in 1h2m3s")), 3723)
        self.assertEqual(retry_after_seconds(RuntimeError("try again in 450ms")), 0.45)
        self.assertEqual(retry_after_seconds(RuntimeError("nothing here")), 0)

    def test_waits_out_short_limits(self):
        waits = []
        llm = FlakyLLM(failures=2, wait="20s")
        self.assertEqual(invoke_with_retry(llm, [], sleep=waits.append).content, "ok")
        self.assertEqual(waits, [21, 21])

    def test_long_waits_fail_with_a_clear_error(self):
        with self.assertRaises(LLMRateLimited) as err:
            invoke_with_retry(FlakyLLM(failures=1, wait="3h0m0s"), [], sleep=lambda s: None)
        self.assertIn("daily token quota", str(err.exception))

    def test_other_errors_are_not_retried(self):
        class Broken:
            calls = 0

            def invoke(self, messages):
                Broken.calls += 1
                raise ValueError("bad request")

        with self.assertRaises(ValueError):
            invoke_with_retry(Broken(), [], sleep=lambda s: None)
        self.assertEqual(Broken.calls, 1)


if __name__ == "__main__":
    unittest.main()
