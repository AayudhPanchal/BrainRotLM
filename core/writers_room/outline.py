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

from core.script_review import ScriptRequirements
from core.writers_room.cast_notes import personas, roles
from core.writers_room.research import FactSheet
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

LINES_PER_BEAT = 2      # a question and its answer
MIN_BEATS = 3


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


PLAN_REQUEST = """\
Plan a short explainer reel for complete beginners as a chain of {beats} beats. Topic: {topic}

The characters:
{cast}
{roles}

Fact sheet (teach only these facts):
{facts}

Each beat is one question and its answer. The first question is one an ordinary person really
has about "{topic}", or a common mistaken belief about it. Every later question follows from the
answer before it: what a curious beginner would ask next, having just heard it. Each answer
teaches one fact from the sheet in plain everyday words and lists the FACT numbers it uses. One
answer uses an everyday comparison, and one beat follows a concrete example step by step. In
order, the beats go from what it is, to how it works, to why it matters. For each beat, say what
the viewer sees on screen meanwhile."""

class Outliner:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def outline(self, topic: str, cast: List[str], sheet: FactSheet, beats: int) -> Outline:
        request = PLAN_REQUEST.format(beats=beats, topic=topic, cast=personas(cast), roles=roles(cast),
                                      facts=sheet.numbered())
        outline = invoke_with_retry(structured(self.llm, Outline), [HumanMessage(content=request)])
        log.info(f"Outline:\n{outline.as_text()}")
        return outline


def beats_for(req: ScriptRequirements) -> int:
    """How many beats fill the script's line budget."""
    middle_lines = (req.min_lines + req.max_lines) / 2
    return max(MIN_BEATS, round(middle_lines / LINES_PER_BEAT))
