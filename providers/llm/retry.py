"""
Rate-limit-aware LLM calls.

Hosted LLMs (Groq's free tier especially) return HTTP 429 with a retry-after
hint ("Please try again in 8m32.784s"). A reel makes ~5-10 LLM calls (draft,
revisions, fact check, image judge), so hitting a per-minute or per-day limit
mid-run is normal. invoke_with_retry waits out the hint when it is short
enough and otherwise fails with a clear, actionable error.
"""

import logging
import re
import time

log = logging.getLogger(__name__)

MAX_WAIT_SECONDS = 15 * 60      # longer than this (e.g. an exhausted daily quota): give up clearly
MAX_ATTEMPTS = 4


class LLMRateLimited(RuntimeError):
    """The LLM provider's rate limit won't reset soon enough to wait for."""


def retry_after_seconds(error: Exception) -> float:
    """Parse 'try again in 1h2m3.5s' / '8m32.7s' / '20s' / '450ms' from a rate-limit error; 0 if absent."""
    text = str(error)
    m = re.search(r"try again in\s+((?:\d+(?:\.\d+)?(?:h|ms|m|s))+)", text, re.I)
    if not m:
        return 0.0
    total = 0.0
    for value, unit in re.findall(r"(\d+(?:\.\d+)?)(h|ms|m|s)", m.group(1)):
        total += float(value) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total


def is_rate_limit(error: Exception) -> bool:
    text = str(error).lower()
    return "429" in text or "rate limit" in text or type(error).__name__ == "RateLimitError"


def invoke_with_retry(llm, messages, sleep=None):
    """llm.invoke(messages), waiting out rate limits (up to MAX_WAIT_SECONDS per wait).
    `llm` may be a chat model or a structured-output runnable built from one."""
    sleep = sleep or time.sleep
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return llm.invoke(messages)
        except Exception as e:
            if not is_rate_limit(e) or attempt == MAX_ATTEMPTS:
                raise
            wait = retry_after_seconds(e) or 10 * attempt
            if wait > MAX_WAIT_SECONDS:
                raise LLMRateLimited(
                    f"LLM rate limit: the provider asks to wait {wait / 60:.0f} min (likely the daily token "
                    f"quota). Re-run later (finished voice lines are cached), or switch LLM_PROVIDER."
                ) from e
            log.warning(f"LLM rate limit reached; waiting {wait:.0f}s as the provider asks "
                        f"(attempt {attempt}/{MAX_ATTEMPTS})")
            sleep(wait + 1)
    raise AssertionError("unreachable")
