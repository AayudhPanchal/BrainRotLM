"""
The Planner of the small room: facts, running joke and outline in one thinking call.

The five-role room planned the teaching first and left the jokes to the Writer, who then followed the plan
and wrote a polite Q&A (ablation A1). Here the plan itself is built on one misunderstanding: every beat is a wrong
guess that follows from it, and the correction teaches the fact, so the jokes and the explanation are one thing.
"""

import logging
from dataclasses import dataclass
from typing import Callable, List, Tuple

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from config.characters import CHARACTERS
from core.script_review import ScriptRequirements
from core.writers_room.cast_notes import personas, roles
from core.writers_room.outline import beats_for
from core.writers_room.research import (CODE_ON_SCREEN_RULE, FACT_SHEET_RULES, FactSheet, Source, log_sheet,
                                        numbered_sources, search_web)
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

QUESTION_SHARE = 0.4        # of an exchange's words; the answer gets the rest
SPARE_FACTS = (1, 3)        # the fact sheet has at least and at most this many more facts than beats


@dataclass(frozen=True)
class Shape:
    """How long the script may be: its exchanges, and the words in each line of one."""
    beats: int
    question_words: int
    answer_words: int


def shape_for(req: ScriptRequirements) -> Shape:
    """The script's budget split over its exchanges, the last of which is the ending."""
    exchanges = beats_for(req)
    words = req.max_words // exchanges
    question_words = round(words * QUESTION_SHARE)
    return Shape(beats=exchanges - 1, question_words=question_words, answer_words=words - question_words)


class GuessBeat(BaseModel):
    """One exchange: a wrong guess, and the fact that corrects it."""
    wrong_guess: str = Field(description="What the asker says, still believing the misunderstanding")
    correction: str = Field(description="The reply: why that is wrong, and the fact that is true instead")
    facts: List[int] = Field(description="The FACT numbers the correction uses")
    show: str = Field(description="What the viewer sees on screen meanwhile, in a few words")


class ReelPlan(FactSheet):
    """The fact sheet and what is built on it, in the order the Planner works it out. One flat answer: with the
    sheet nested inside it, gpt-oss-120b closed the brackets in the wrong place and Groq refused the answer."""
    misunderstanding: str = Field(description="What the asker wrongly believes from the first line to the last")
    beats: List[GuessBeat]
    payoff: str = Field(description="How the ending brings the misunderstanding back")

    def beats_as_text(self) -> str:
        """The exchanges as the Writer reads them: without fact numbers, which once ended up being spoken."""
        return "\n".join(f"BEAT {number}\n  GUESS: {beat.wrong_guess}\n  CORRECTION: {beat.correction}\n  SHOW: {beat.show}"
                         for number, beat in enumerate(self.beats, 1))


REQUEST = """\
You are planning a short, funny explainer reel for complete beginners. Topic: {topic}

The characters:
{cast}
{roles}

Search results:
{results}

Work in this order.

FACT SHEET. """ + FACT_SHEET_RULES + "\n" + CODE_ON_SCREEN_RULE + """

MISUNDERSTANDING. The one wrong idea {believer} holds on to for the whole reel: a word in the name
"{topic}" taken as a real, physical, everyday thing: an object, a place, a person, food, a job. Something
a viewer can picture and {believer} can have plans for. For browser cookies: they are real cookies, and
every website is baking them. Invent one for this topic; never reuse the example.

BEATS. {beats} exchanges, each a wrong guess and its correction.
- The first wrong guess states the misunderstanding as if it were obvious.
- Every later wrong guess takes the correction before it and explains it with that same physical thing, so
  the misunderstanding grows instead of going away. For the cookies: told they are notes about you, the next
  guess is "So someone wrote on my cookie?" A plain question such as "How does it work?" is not a wrong guess.
- Each correction says why that guess is wrong and teaches one fact from your sheet in plain words, in at
  most {answer_words} words.
- In order, the corrections go from what it is, to how it works step by step, to why it matters.
- List the numbers of the facts a beat uses, counting your facts from 1. The numbers go only in that list.
- Write what is said without the speaker's name. Say what the viewer sees meanwhile, in a few words.

PAYOFF. How the ending brings the physical thing back: {believer} has understood, and still cannot let it
go. For the cookies: told to reject them all, "Then what have I been eating?" It is a joke, not a summary."""


class Planner:

    def __init__(self, llm: BaseChatModel, search: Callable[[str], List[Source]] = search_web):
        self.llm = llm
        self.search = search

    def plan(self, topic: str, cast: List[str], req: ScriptRequirements) -> Tuple[List[Source], ReelPlan]:
        sources = self.search(topic)
        shape = shape_for(req)
        fewest, most = SPARE_FACTS
        request = REQUEST.format(topic=topic, cast=personas(cast), roles=roles(cast),
                                 results=numbered_sources(sources), believer=believer(cast),
                                 min_facts=shape.beats + fewest, max_facts=shape.beats + most,
                                 beats=shape.beats, answer_words=shape.answer_words)
        plan = invoke_with_retry(structured(self.llm, ReelPlan), [HumanMessage(content=request)])
        log_sheet(plan, sources)
        log.info(f"Misunderstanding: {plan.misunderstanding}\n{plan.beats_as_text()}\nPayoff: {plan.payoff}")
        return sources, plan


def believer(cast: List[str]) -> str:
    """Who holds the misunderstanding: the asker, or the viewer a narrator talks to."""
    return CHARACTERS[cast[0]].name if len(cast) > 1 else "the viewer"
