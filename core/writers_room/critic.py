"""
The Critic: one review of the finished draft, as the technical editor and the head writer at once.

It checks the facts against the fact sheet, whether each line follows from the one before, and
whether each line sounds like its character and lands. Every note names one line or card, so the
Editor rewrites only that. Wrong facts, lines that do not follow and garbled lines must be fixed;
the rest are improvements.
"""

import logging
from typing import List, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from core.fact_check import says_it_is_fine
from core.script_model import DialogueScript, numbered_for_review
from core.writers_room.cast_notes import asker_rule, personas
from core.writers_room.research import FactSheet
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

MAX_NOTES = 6
MUST_FIX = ("wrong_fact", "does_not_follow", "garbled")


class Note(BaseModel):
    place: Literal["LINE", "VISUAL"] = Field(description="LINE for a spoken line, VISUAL for on-screen text")
    number: int = Field(description="The LINE or VISUAL number as shown in the script")
    kind: Literal["wrong_fact", "does_not_follow", "garbled", "hard_to_follow", "out_of_character"]
    problem: str = Field(description="What is wrong with it")
    fix: str = Field(description="How it should be instead: the correct fact, the missing step, "
                                 "plainer words, or the line in the character's own voice")

    @property
    def must_fix(self) -> bool:
        return self.kind in MUST_FIX

    def as_flag(self) -> str:
        """The note as the Editor reads it (core/targeted_fixes.py finds its place and number)."""
        return f"{self.kind} - {self.place} {self.number}: {self.problem} -> {self.fix}"


class Critique(BaseModel):
    notes: List[Note] = Field(default_factory=list)

    @property
    def must_fix(self) -> List[Note]:
        return [note for note in self.notes if note.must_fix]


SYSTEM = """\
You are the editor of a short explainer reel for ordinary viewers, reviewing it before it is
published. The cast:
{cast}
{asker_rule}

Note only real problems, the most important first, at most {max_notes}:
- wrong_fact: a line or on-screen text that contradicts the fact sheet, or is wrong. A claim the
  sheet does not cover is fine if a knowledgeable viewer would agree with it.
- does_not_follow: a line that does not answer or follow from the line before it, so the viewer
  loses the thread.
- garbled: a line that is unfinished, or not a sentence anyone would say aloud.
- hard_to_follow: a line an ordinary viewer would not understand: jargon left unexplained, or too
  much in one line.
- out_of_character: a line this character would never say, or would say differently.
Never note a joke, a deliberate wrong guess that gets corrected, or anything only to say it is fine."""

REQUEST = """\
Topic: {topic}

Fact sheet:
{facts}

Script (spoken lines, then on-screen text):
{script}

Return no notes if nothing needs changing."""


class Critic:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def review(self, script: DialogueScript, sheet: FactSheet) -> Critique:
        """The notes on `script`; none, with a warning, if the model is unavailable."""
        system = SYSTEM.format(cast=personas(script.cast), asker_rule=asker_rule(script.cast), max_notes=MAX_NOTES)
        request = REQUEST.format(topic=script.topic, facts=sheet.numbered(), script=numbered_for_review(script))
        try:
            critique = invoke_with_retry(structured(self.llm, Critique),
                                         [SystemMessage(content=system), HumanMessage(content=request)])
        except Exception as e:
            log.warning(f"The Critic is unavailable ({e}); this version goes out unreviewed")
            return Critique()
        notes = [note for note in critique.notes if not says_it_is_fine(note.fix)][:MAX_NOTES]
        log.info(f"Critique: {len(notes)} note(s), {sum(note.must_fix for note in notes)} to fix")
        for note in notes:
            log.info(f"  - {note.as_flag()}")
        return Critique(notes=notes)
