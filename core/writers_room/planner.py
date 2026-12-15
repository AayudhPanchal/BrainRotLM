"""
The Planner of the small room: facts, running joke and outline in one thinking call.

The five-role room planned the teaching first and left the jokes to the Writer, who then followed the plan
and wrote a polite Q&A (ablation A1). Here the plan itself is built on one misunderstanding: every beat is a wrong
guess that follows from it, and the correction teaches the fact, so the jokes and the explanation are one thing.
"""

import logging
import re
from dataclasses import dataclass
from typing import Callable, List, Tuple

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, field_validator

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
PLAN_ATTEMPTS = 3
COPIED_SHARE = 0.6          # of a line's words found in one line of the example: it was copied


# What qwen3:14b sometimes leaves in a line: "(Fact 3)", and the "/think" its chat template adds to the request.
_NOT_SPOKEN = re.compile(r"\s*(?:\(facts?[\s\d,and]+\)|/(?:no_)?think\b)", re.I)


def _spoken_only(text: str) -> str:
    return _NOT_SPOKEN.sub("", text).strip()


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

    _clean = field_validator("wrong_guess", "correction")(_spoken_only)


class ReelPlan(FactSheet):
    """The fact sheet and what is built on it, in the order the Planner works it out. One flat answer: with the
    sheet nested inside it, gpt-oss-120b closed the brackets in the wrong place and Groq refused the answer."""
    misunderstanding: str = Field(description="What the asker wrongly believes from the first line to the last")
    beats: List[GuessBeat]
    payoff: str = Field(description="How the ending brings the misunderstanding back")

    _clean = field_validator("misunderstanding", "payoff")(_spoken_only)

    def beats_as_text(self) -> str:
        """The exchanges as the Writer reads them: without the numbers of the facts."""
        return "\n".join(f"BEAT {number}\n  GUESS: {beat.wrong_guess}\n  CORRECTION: {beat.correction}\n  SHOW: {beat.show}"
                         for number, beat in enumerate(self.beats, 1))


EXAMPLE = """\
  TOPIC: The stock market
  MISUNDERSTANDING: The stock market is a vegetable market, and Michael goes there to buy dinner.
  GUESS: I went to the stock market. Nobody sold me a single tomato.
  CORRECTION: They sell slices of companies. You cannot eat one.
  GUESS: So how fresh is my slice?
  CORRECTION: Its price moves every second, as long as fools keep bidding.
  PAYOFF: Fine. Then one kilo of Apple, please."""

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
"{topic}" taken as a real, physical, everyday thing that has nothing to do with computers or science: food,
an animal, a person, a place, a job. Say in one sentence what the thing is and what {believer} thinks it does.

BEATS. {beats} exchanges, each a wrong guess and its correction.
- The first wrong guess states the misunderstanding as if it were obvious.
- Every later wrong guess takes the correction before it and explains it with that same physical thing. The
  thing is in every guess; {believer} never finds out halfway that it is not real. A plain question such as
  "How does it work?" is not a wrong guess.
- Each correction answers exactly that guess and teaches one fact from your sheet in plain words. It is said
  by {explainer}, with {explainer}'s attitude and from {explainer}'s own world, never like a textbook. No two
  corrections start with the same word or use the same put-down. No number that is not in your sheet.
- A wrong guess has at most {question_words} words, a correction at most {answer_words}.
- In order, the corrections go from what it is, to how it works step by step, to why it matters.
- "facts" lists the numbers of the facts a beat uses, counting your facts from 1. Never write a fact's number
  in the guess or the correction.
- Write what is said without the speaker's name. Say what the viewer sees meanwhile, in a few words.

PAYOFF. The last line, in at most {question_words} words: {believer} has understood, and still cannot let
the physical thing go. It is a joke, not a summary.

EXAMPLE, the first two exchanges for another topic. Copy its shape, never its words:
""" + EXAMPLE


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
                                 explainer=CHARACTERS[cast[-1]].name,
                                 min_facts=shape.beats + fewest, max_facts=shape.beats + most,
                                 beats=shape.beats, question_words=shape.question_words,
                                 answer_words=shape.answer_words)
        plan = self._original_plan(request)
        log_sheet(plan, sources)
        log.info(f"Misunderstanding: {plan.misunderstanding}\n{plan.beats_as_text()}\nPayoff: {plan.payoff}")
        return sources, plan

    def _original_plan(self, request: str) -> ReelPlan:
        """A plan of its own: qwen3:14b once copied an exchange from the example into another topic."""
        for _ in range(PLAN_ATTEMPTS):
            plan = invoke_with_retry(structured(self.llm, ReelPlan), [HumanMessage(content=request)])
            copied = copied_lines(plan)
            if not copied:
                return plan
            log.info(f"The plan copies the example, planning again: {copied}")
        raise RuntimeError("Every plan copied lines from the prompt's example.")


def copied_lines(plan: ReelPlan) -> List[str]:
    """The plan's spoken lines that are mostly a line of the example."""
    example = [_word_set(line.split(":", 1)[1]) for line in EXAMPLE.splitlines()]
    spoken = [line for beat in plan.beats for line in (beat.wrong_guess, beat.correction)] + [plan.payoff]
    return [line for line in spoken
            if any(len(_word_set(line) & words) >= COPIED_SHARE * len(_word_set(line)) for words in example)]


def _word_set(text: str) -> set:
    return set(re.findall(r"[a-z']+", text.lower()))


def believer(cast: List[str]) -> str:
    """Who holds the misunderstanding: the asker, or the viewer a narrator talks to."""
    return CHARACTERS[cast[0]].name if len(cast) > 1 else "the viewer"
