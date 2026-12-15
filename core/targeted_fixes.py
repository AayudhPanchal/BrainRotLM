"""
Targeted fixes: correct only the lines and visuals a reviewer flagged.

Whole-script rewrites to fix one wrong fact kept breaking what already worked (length,
visual pacing, speaker balance) and were thrown away, so the fact stayed wrong
(docs/DECISIONS.md, D21). Here each flagged LINE gets one small request ("rewrite this
line so it is correct, in character, about as long") and each flagged VISUAL one request
for a corrected tag of the same type. Everything else in the script stays as it was.
"""

import copy
import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from config.characters import CHARACTERS
from core.script_model import DialogueScript, visual_markup
from core.script_parser import clean_spoken, parse_visual_tag
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

LINE_FIX_REQUEST = """\
A reviewer found a problem in one line of this reel's script.

Topic: {topic}
The line before it: {before}
The line ({speaker}): {text}
The line after it: {after}
Problem: {problem}

Rewrite ONLY this line so it is correct, fits between its neighbours, still sounds exactly like {name}
({persona}), and is about as long ({words} words, at most {max_words}).
Output only the new spoken line: no name label, no quotes, no tags."""

VISUAL_FIX_REQUEST = """\
A reviewer found a problem in one on-screen card of this reel.

Topic: {topic}
The card: {markup}
Problem: {problem}

Write the corrected card as ONE VISUAL tag of the same type, following the same
VISUAL rules as before. Output only the VISUAL tag."""

MAX_LINE_WORDS = 30


@dataclass(frozen=True)
class Flag:
    kind: str           # "LINE" or "VISUAL"
    number: int         # 1-based, as the reviewer saw it
    problem: str


def parse_flags(findings: List[str]) -> List[Flag]:
    """Reviewer findings ("Fact check — LINE 5: ... -> ...") as flags; others are ignored."""
    flags = []
    for finding in findings:
        match = re.search(r"\b(LINE|VISUAL)\s*(\d+)\s*:\s*(.+)", finding, re.I)
        if match:
            flags.append(Flag(match.group(1).upper(), int(match.group(2)), match.group(3).strip()))
    return flags


class TargetedFixer:

    def __init__(self, llm, system_prompt: str):
        self.llm = llm
        self.system_prompt = system_prompt    # the writer's brief: the VISUAL rules live there

    def fix(self, script: DialogueScript, findings: List[str]) -> DialogueScript:
        """A copy of `script` with each flagged line or visual replaced (when the model gives a usable fix)."""
        fixed = copy.deepcopy(script)
        for flag in parse_flags(findings):
            if flag.kind == "LINE":
                self._fix_line(fixed, flag)
            else:
                self._fix_visual(fixed, flag)
        return fixed

    def _fix_line(self, script: DialogueScript, flag: Flag) -> None:
        index = flag.number - 1
        if not 0 <= index < len(script.lines):
            return
        line = script.lines[index]
        member = CHARACTERS.get(line.speaker)
        request = LINE_FIX_REQUEST.format(
            topic=script.topic, speaker=line.speaker, text=line.text, problem=flag.problem,
            before=_spoken_at(script, index - 1), after=_spoken_at(script, index + 1),
            name=member.name if member else line.speaker, persona=member.persona if member else "",
            words=len(line.text.split()), max_words=MAX_LINE_WORDS)
        answer = self._ask(request)
        replacement = clean_spoken(answer.strip().strip('"“”')) if answer else ""
        if not replacement or len(replacement.split()) > MAX_LINE_WORDS or "<" in answer:
            log.warning(f"  no usable fix for line {flag.number}")
            return
        log.info(f"  fixed line {flag.number}: {replacement}")
        line.text = replacement

    def _fix_visual(self, script: DialogueScript, flag: Flag) -> None:
        index = flag.number - 1
        if not 0 <= index < len(script.visuals):
            return
        visual = script.visuals[index]
        markup = visual_markup(visual)
        corrected = parse_visual_tag(self._ask(VISUAL_FIX_REQUEST.format(
            topic=script.topic, markup=markup, problem=flag.problem)) or "")
        if corrected is None or corrected.kind != visual.kind:
            log.warning(f"  no usable fix for visual {flag.number}")
            return
        corrected.line_index = visual.line_index
        script.visuals[index] = corrected
        log.info(f"  fixed visual {flag.number}: {corrected.caption or corrected.content}".replace("\n", " | "))

    def _ask(self, request: str) -> Optional[str]:
        try:
            return invoke_with_retry(self.llm, [SystemMessage(content=self.system_prompt),
                                                HumanMessage(content=request)]).content
        except Exception as e:
            log.warning(f"  fix request failed ({e})")
            return None


def _spoken_at(script: DialogueScript, index: int) -> str:
    """A neighbouring line as the request shows it; the script may start or end there."""
    if not 0 <= index < len(script.lines):
        return "(none)"
    line = script.lines[index]
    return f"{line.speaker}: {line.text}"
