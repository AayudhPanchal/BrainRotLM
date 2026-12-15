"""
The Researcher: the facts a script may teach, each with the source it came from.

A web search (DuckDuckGo, through ddgs) finds pages about the topic, and the model distils the
extracts the search engine shows into a short fact sheet. Without a connection the model writes
the sheet from its own knowledge, and every fact is logged as unsourced.
"""

import logging
from typing import Callable, List, Tuple

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

SEARCH_QUERIES = ("{topic}", "{topic} explained simply")
RESULTS_PER_QUERY = 4
MIN_FACTS = 6
MAX_FACTS = 10
OWN_KNOWLEDGE = 0       # the source number of a fact that no search result supports


class Source(BaseModel):
    """One search result: the page, and the extract of it the search engine shows."""
    title: str
    url: str
    extract: str


class Fact(BaseModel):
    claim: str = Field(description="One specific, true sentence a beginner needs")
    source: int = Field(description="The number of the search result that supports it, or 0 if none does")


class FactSheet(BaseModel):
    """What the reel may teach."""
    code_on_screen: bool = Field(description="True if a viewer would expect to see real code, a query or a command")
    facts: List[Fact]

    def numbered(self) -> str:
        return "\n".join(f"FACT {number}: {fact.claim}" for number, fact in enumerate(self.facts, 1))


FACT_SHEET_RULES = """\
Write the fact sheet the script will be built on: {min_facts} to {max_facts} short claims, each
specific and true ("your photo is copied onto three machines, so one can catch fire and you keep
it", not "computers work together"). Together they cover what it is, what happens step by step and
why, one surprising true number, and one mistake people make. Give each claim the number of the
search result that supports it, or 0 if none does. Never invent a number: a number that no result
gives must be one you are certain of."""

CODE_ON_SCREEN_RULE = """\
Also say whether a viewer would expect to SEE real source code, a query or a terminal command: yes
for programming, algorithms, coding interviews, SQL or command-line tools; no for how a product,
technology, AI model, natural process or everyday thing works."""

REQUEST = """\
You are researching a short explainer reel for complete beginners. Topic: {topic}

Search results:
{results}

""" + FACT_SHEET_RULES + "\n\n" + CODE_ON_SCREEN_RULE

NO_RESULTS = "(none: the search was unavailable, so use your own knowledge and give every claim source 0)"


def search_web(topic: str) -> List[Source]:
    """Pages about the topic, each once; none if the search is unavailable."""
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            hits = [hit for query in SEARCH_QUERIES
                    for hit in ddgs.text(query.format(topic=topic), max_results=RESULTS_PER_QUERY)]
    except Exception as e:
        log.warning(f"Web search unavailable ({e}); the facts come from the model's own knowledge")
        return []
    return pages(hits)


def pages(hits: List[dict]) -> List[Source]:
    """The search hits that name a page anyone can open, each once. Some search engines return
    their own redirect paths ("/go/v1/...") instead, which cannot back up a fact."""
    sources, seen = [], set()
    for hit in hits:
        url = hit.get("href", "")
        if url.startswith(("http://", "https://")) and url not in seen:
            seen.add(url)
            sources.append(Source(title=hit.get("title", ""), url=url, extract=hit.get("body", "")))
    if len(sources) < len(hits):
        log.info(f"Search: kept {len(sources)} of {len(hits)} results (the rest were repeats or had no page address)")
    return sources


class Researcher:

    def __init__(self, llm: BaseChatModel, search: Callable[[str], List[Source]] = search_web):
        self.llm = llm
        self.search = search

    def research(self, topic: str) -> Tuple[List[Source], FactSheet]:
        sources = self.search(topic)
        request = REQUEST.format(topic=topic, results=numbered_sources(sources),
                                 min_facts=MIN_FACTS, max_facts=MAX_FACTS)
        sheet = invoke_with_retry(structured(self.llm, FactSheet), [HumanMessage(content=request)])
        log_sheet(sheet, sources)
        return sources, sheet


def numbered_sources(sources: List[Source]) -> str:
    if not sources:
        return NO_RESULTS
    return "\n".join(f"[{number}] {source.title}\n    {source.extract}" for number, source in enumerate(sources, 1))


def log_sheet(sheet: FactSheet, sources: List[Source]) -> None:
    log.info(f"Fact sheet: {len(sheet.facts)} facts; code on screen: {'yes' if sheet.code_on_screen else 'no'}")
    unsourced = 0
    for number, fact in enumerate(sheet.facts, 1):
        if OWN_KNOWLEDGE < fact.source <= len(sources):
            origin = sources[fact.source - 1].url
        else:
            origin = "unsourced (the model's own knowledge)"
            unsourced += 1
        log.info(f"  FACT {number}: {fact.claim}  [{origin}]")
    if unsourced:
        log.warning(f"{unsourced} of {len(sheet.facts)} facts have no source")
