"""
Comedy and character review: a head writer's punch-ups, applied line by line.

The fact checker makes sure a script is right; this makes sure it is worth watching.
A separate call, with a comedy-writer persona, reads the finished script against the
cast's personas and names the few lines that are flat, generic or out of character,
each with a funnier, in-character replacement, as structured output (PunchUpAnswer).

The replacements are swapped into those lines directly (speaker, emotion and visuals
stay as they are). Asking the model to rewrite the whole script instead broke its
structure (docs/DECISIONS.md, D14-D15). The writer keeps the result only if the
structure is no worse and the facts still check out. Fails open: no punch-ups if the
LLM is unavailable.
"""

import copy
import logging
import re
from dataclasses import dataclass
from typing import List, Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from config.characters import CHARACTERS
from core.script_model import DialogueScript
from core.script_parser import clean_spoken
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

MAX_PUNCH_UPS = 4
# A replacement may grow to twice the line it replaces (at least 14 words), within a line's 30-word limit.
MAX_GROWTH = 2.0
MIN_ALLOWED_WORDS = 14
MAX_LINE_WORDS = 30
MAX_ASKER_WORDS = 14

SYSTEM = """\
You are the head writer of a hit sitcom, punching up a 45-second explainer reel
in which these characters teach a topic:

{cast}

You judge two things only: is each line FUNNY or charged with attitude, and does
it sound unmistakably like THAT character (their obsessions, pet phrases and
attitude)? A character never uses another character's catchphrase. You never
touch the facts: a replacement keeps every fact, number and claim of the line it
replaces, stays about the same length, and is plain spoken text (no names as
labels, no stage directions, no quotes)."""

REQUEST = """\
Topic: {topic}

{script}

{must_fix}Name the {max_punch_ups} weakest lines at most: generic, flat, or out of character.
For each, give its LINE number, why it is weak, and the replacement line that is
funnier and more in character (the spoken words only).
Stay within each line's word limit, shown next to it: a longer replacement is thrown away.
Return no punch-ups if every line already lands."""


class Rewrite(BaseModel):
    """One weak line and its replacement."""
    line: int = Field(description="The LINE number as shown in the script")
    why_weak: str
    replacement: str = Field(description="The new line: spoken words only, no name label, no quotes")


class PunchUpAnswer(BaseModel):
    """The head writer's punch-ups; none if every line already lands."""
    rewrites: List[Rewrite] = Field(default_factory=list)


@dataclass(frozen=True)
class PunchUp:
    line_number: int        # 1-based, as shown to the model
    reason: str
    replacement: str


def usable_punch_ups(answer: PunchUpAnswer) -> List[PunchUp]:
    """The answer's rewrites as punch-ups, cleaned of labels and quotes, at most MAX_PUNCH_UPS."""
    punch_ups = []
    for rewrite in answer.rewrites:
        replacement = _spoken_replacement(rewrite.replacement)
        if replacement:
            punch_ups.append(PunchUp(rewrite.line, rewrite.why_weak, replacement))
    return punch_ups[:MAX_PUNCH_UPS]


def _spoken_replacement(text: str) -> str:
    """The words to say: the part after the last arrow, without a "Name:" label or wrapping quotes."""
    text = re.split(r"\s*->\s*", text)[-1]
    text = re.sub(r"^\s*[A-Z][a-z]+\s*:\s*", "", text)
    return clean_spoken(text.strip().strip('"“”'))


def word_limit(text: str) -> int:
    """The longest replacement a line may get."""
    return int(min(MAX_LINE_WORDS, max(MIN_ALLOWED_WORDS, MAX_GROWTH * len(text.split()))))


def _numbered_with_limits(script: DialogueScript) -> str:
    """The script as the editor sees it. The asker only gets to make short remarks."""
    asker = script.cast[0] if len(script.cast) > 1 else None
    rows = []
    for number, line in enumerate(script.lines, start=1):
        limit = word_limit(line.text)
        if line.speaker == asker:
            limit = min(limit, MAX_ASKER_WORDS)
        rows.append(f"LINE {number} {line.speaker} (at most {limit} words): {line.text}")
    return "\n".join(rows)


def apply_punch_ups(script: DialogueScript, punch_ups: List[PunchUp]) -> DialogueScript:
    """A copy of `script` with each punched-up line's text replaced. Replacements that point at
    no line or balloon in length are skipped."""
    punched = copy.deepcopy(script)
    for punch_up in punch_ups:
        index = punch_up.line_number - 1
        if not 0 <= index < len(punched.lines):
            continue
        line = punched.lines[index]
        if len(punch_up.replacement.split()) > word_limit(line.text):
            log.info(f"  skipped punch-up of line {punch_up.line_number}: too long")
            continue
        line.text = punch_up.replacement
    return punched


class ComedyEditor:

    def __init__(self, llm):
        self.llm = llm

    def review(self, script: DialogueScript, must_fix: Sequence[str] = ()) -> List[PunchUp]:
        """Punch-ups for the weakest lines; `must_fix` are known problems (e.g. a borrowed
        catchphrase) whose lines must be among them."""
        cast = "\n".join(f"- {CHARACTERS[key].persona}" for key in script.cast if key in CHARACTERS)
        lines = _numbered_with_limits(script)
        known = "".join(f"MUST FIX: {problem}\n" for problem in must_fix)
        try:
            answer = invoke_with_retry(structured(self.llm, PunchUpAnswer), [
                SystemMessage(content=SYSTEM.format(cast=cast)),
                HumanMessage(content=REQUEST.format(topic=script.topic, script=lines, must_fix=known,
                                                    max_punch_ups=MAX_PUNCH_UPS)),
            ])
        except Exception as e:
            log.warning(f"Comedy review unavailable ({e}); skipping")
            return []
        punch_ups = usable_punch_ups(answer)
        log.info(f"Comedy review: {len(punch_ups)} punch-up(s)")
        for punch_up in punch_ups:
            log.info(f"  - line {punch_up.line_number} ({punch_up.reason}): {punch_up.replacement}")
        return punch_ups
