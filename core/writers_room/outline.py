"""
The Outliner: the fact sheet becomes a chain of beats, each a question and the answer that teaches one fact.

Every question follows from the answer before it, so the finished conversation hangs together.
The outline plans the teaching only; the jokes come later, from the Writer. A reviewer checks the
outline against the fact sheet once, while it is still short and cheap to change.
"""

import logging
from typing import List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from config.characters import CHARACTERS
from core.writers_room.research import FactSheet
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)


class Beat(BaseModel):
    question: str = Field(description="What the asker wonders now, following from the previous answer")
    answer: str = Field(description="The answer: one fact from the sheet, in plain everyday words")
    facts: List[int] = Field(description="The FACT numbers the answer uses")
    show: str = Field(description="What the viewer sees on screen meanwhile, in a few words")


class Outline(BaseModel):
    beats: List[Beat]

    def as_text(self) -> str:
        rows = []
        for number, beat in enumerate(self.beats, 1):
            facts = ", ".join(str(fact) for fact in beat.facts) or "none"
            rows += [f"BEAT {number} (facts {facts})",
                     f"  Q: {beat.question}",
                     f"  A: {beat.answer}",
                     f"  SHOW: {beat.show}"]
        return "\n".join(rows)


class BeatNote(BaseModel):
    beat: int = Field(description="The BEAT number")
    problem: str
    fix: str


class OutlineReview(BaseModel):
    notes: List[BeatNote] = Field(default_factory=list)


PLAN_REQUEST = """\
Plan a short explainer reel for complete beginners as a chain of {beats} beats. Topic: {topic}

The characters:
{cast}
{roles}

Fact sheet (teach only these facts):
{facts}

Each beat is one question and its answer. The first question is the literal-minded
misunderstanding a beginner might have about "{topic}". Every later question follows from the
answer before it: what a curious beginner would ask next, having just heard it. Each answer
teaches one fact from the sheet in plain words and lists the FACT numbers it uses. In order, the
beats go from what it is, to how it works step by step, to why it matters. For each beat, say what
the viewer sees on screen meanwhile. Plan the teaching only: no jokes and no punchline, the writer
adds those."""

CHECK_REQUEST = """\
Check this plan for a beginners' explainer against its fact sheet.

Fact sheet:
{facts}

Plan:
{outline}

Note a beat only if its answer says something the facts it lists do not support, or its question
does not follow from the answer before it. Give the beat number, the problem and the fix.
Return no notes if the plan is sound."""

REPLAN_NOTE = """

Your first plan:
{outline}

A reviewer found these problems. Plan again, fixing them and keeping everything else:
{notes}"""


class Outliner:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def outline(self, topic: str, cast: List[str], sheet: FactSheet, beats: int) -> Outline:
        """A checked outline: planned once, and planned again if the check finds problems."""
        request = PLAN_REQUEST.format(beats=beats, topic=topic, cast=_personas(cast), roles=_roles(cast),
                                      facts=sheet.numbered())
        outline = self._ask(Outline, request)
        log.info(f"Outline:\n{outline.as_text()}")
        notes = self._ask(OutlineReview, CHECK_REQUEST.format(facts=sheet.numbered(), outline=outline.as_text())).notes
        if not notes:
            log.info("Outline check: no problems")
            return outline
        listed = "\n".join(f"- BEAT {note.beat}: {note.problem} -> {note.fix}" for note in notes)
        log.info(f"Outline check: {len(notes)} problem(s), planning again\n{listed}")
        outline = self._ask(Outline, request + REPLAN_NOTE.format(outline=outline.as_text(), notes=listed))
        log.info(f"Outline, planned again:\n{outline.as_text()}")
        return outline

    def _ask(self, schema, request: str):
        return invoke_with_retry(structured(self.llm, schema), [HumanMessage(content=request)])


def _personas(cast: List[str]) -> str:
    return "\n".join(f"- {CHARACTERS[key].persona}" for key in cast)


def _roles(cast: List[str]) -> str:
    asker = CHARACTERS[cast[0]].name
    if len(cast) == 1:
        return f"{asker} narrates alone, asking the viewer's questions aloud and answering them."
    explainers = " and ".join(CHARACTERS[key].name for key in cast[1:])
    return f"{asker} asks; {explainers} explains."
