"""
LLM check that an image search result actually shows the concept on the card.

Keyword ranking can't tell "TCP connection termination" from "TCP half-open
connection" — both share the words. The judge reads each candidate's title
and page, plus the card caption and the line being spoken, and keeps only
those that clearly depict that exact concept, best first.

It fails open: if the LLM errors or answers nonsense, the keyword ranking is
used unchanged, so a judge outage never breaks a render.
"""

import logging
import re
from typing import Dict, List
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage, SystemMessage

from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

MAX_CANDIDATES = 6

SYSTEM = """\
You pick images for a computer-science explainer video. You only see each
image's title and the web page it comes from. Reject anything about a
different concept, a different technology, a product page, a meme, or a
generic photo. Be strict: an unrelated image is worse than no image."""

REQUEST = """\
Card caption: "{caption}"
The narrator is saying: "{context}"

Candidates:
{candidates}

Reply with the numbers of the candidates that clearly show exactly this
concept, best first, separated by commas (e.g. "3, 1"). Reply NONE if none do."""


class ImageJudge:

    def __init__(self, llm):
        self.llm = llm

    def choose(self, results: List[Dict], caption: str, context: str = "") -> List[Dict]:
        if not results:
            return results
        shortlist = results[:MAX_CANDIDATES]
        listing = "\n".join(f"{i + 1}. {r.get('title', '').strip()[:120]} | {urlparse(r.get('url', '')).netloc}"
                            for i, r in enumerate(shortlist))
        try:
            answer = invoke_with_retry(self.llm, [
                SystemMessage(content=SYSTEM),
                HumanMessage(content=REQUEST.format(caption=caption, context=context, candidates=listing)),
            ]).content or ""
        except Exception as e:
            log.warning(f"Image judge unavailable ({e}); using keyword ranking")
            return results
        return self.parse(answer, shortlist, results)

    @staticmethod
    def parse(answer: str, shortlist: List[Dict], results: List[Dict]) -> List[Dict]:
        if re.search(r"\bnone\b", answer, re.I) and not re.search(r"\d", answer):
            return []
        picks = []
        for number in re.findall(r"\d+", answer):
            index = int(number) - 1
            if 0 <= index < len(shortlist) and shortlist[index] not in picks:
                picks.append(shortlist[index])
        if not picks:
            log.warning(f"Image judge gave no usable answer ({answer[:60]!r}); using keyword ranking")
            return results
        return picks
