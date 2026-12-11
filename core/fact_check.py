"""
Independent technical review of a script's facts.

The writer's own revision loop fixes structure (length, pacing, code
validity); this is a separate call with a strict reviewer persona that only
looks for things a senior engineer would object to: wrong facts, wrong
complexities, misleading simplifications, code that doesn't do what the
narration says. Findings are fed back into the writer's revision loop as
editor's notes. The verdict comes back as structured output (FactCheckVerdict),
not free text to scrape. Fails open (returns no findings) if the LLM is unavailable.
"""

import logging
import re
from typing import List, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from core.script_model import DialogueScript
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

SYSTEM = """\
You are a senior software engineer and CS educator reviewing a short explainer
script before it is published to thousands of developers. Flag only things a
knowledgeable viewer would call WRONG — not missing nuance, simplifications that
are still true, style, jokes or character voice. Analogies are fine as long as
they don't teach something false.

The script is a conversation: {asker} is the ASKER, whose wrong guesses and
naive questions are deliberate (lines marked ASKER). Do NOT flag an asker line
just because it is wrong; flag it only if the explainer never corrects it.
Jokes, catchphrases and in-character tangents are never technical problems.

Check every number, complexity (O of ...), and every on-screen VISUAL text and
code especially carefully: viewers screenshot those."""

REQUEST = """\
Topic: {topic}

Script (spoken lines, plus on-screen visuals):
{script}

List every technical problem: a wrong fact, wrong complexity or number, a
misleading simplification that would make a viewer believe something false,
code that is wrong or doesn't match what is said, or a caption/keypoint that is
inaccurate. Give each as a finding: LINE or VISUAL, its number, what is wrong,
and the correct version.
Go through EVERY line and EVERY visual, but list ONLY real errors: never list
something to say it is correct, a joke, or "could be more precise".
Return no findings if nothing is wrong."""


class FactFinding(BaseModel):
    """One wrong claim in the script."""
    place: Literal["LINE", "VISUAL"] = Field(description="LINE for a spoken line, VISUAL for on-screen text")
    number: int = Field(description="The LINE or VISUAL number as shown in the script")
    wrong: str = Field(description="What is wrong")
    correct: str = Field(description="The correct version")

    def as_note(self) -> str:
        """The editor's note the writer revises from (core/targeted_fixes.py reads its place and number)."""
        return f"Fact check — {self.place} {self.number}: {self.wrong} -> {self.correct}"


class FactCheckVerdict(BaseModel):
    """Everything wrong in the script; no findings if it is all correct."""
    findings: List[FactFinding] = Field(default_factory=list)


def _numbered(script: DialogueScript) -> str:
    """Spoken lines (the asker's marked), then on-screen text as its own numbered section.
    Pictures are illustrations of analogies, not claims, so only their caption is checked."""
    asker = script.cast[0] if len(script.cast) > 1 else None
    rows = ["SPOKEN LINES:"]
    for i, line in enumerate(script.lines):
        role = " (ASKER)" if line.speaker == asker else ""
        rows.append(f"LINE {i + 1} {line.speaker}{role}: {line.text}")
    rows += ["", "ON-SCREEN TEXT (cards, captions, code):"]
    for k, v in enumerate(script.visuals, 1):
        if v.kind == "highlight" or (v.kind == "image" and not v.caption):
            continue
        if v.kind == "flow":
            text = f"{v.caption}: " + " -> ".join(v.content.splitlines())
        elif v.kind == "layers":
            text = f"{v.caption} (top to bottom): " + " / ".join(v.content.splitlines())
        elif v.kind == "image":
            text = f"caption of an illustration: {v.caption}"
        elif v.kind == "code":
            rows.append(f"VISUAL {k} [code, {v.lang}, shown at line {v.line_index + 1}]:\n```\n{v.content}\n```")
            continue
        else:
            text = v.content
        rows.append(f"VISUAL {k} [{v.kind}, shown at line {v.line_index + 1}]: " + text.replace("\n", " | "))
    return "\n".join(rows)


# Reviewers sometimes list things only to say they are fine; those are not findings.
_NOT_A_PROBLEM = re.compile(
    r"\b(?:is|are) (?:correct|accurate|fine)\b|\bnot (?:incorrect|misleading|wrong)\b|\bno (?:issue|problem)\b"
    r"|\bis a joke\b|\bcould be more precise\b", re.I)


def real_problems(verdict: FactCheckVerdict) -> List[str]:
    """The verdict's findings as editor's notes, without those that only say an item is fine."""
    return [finding.as_note() for finding in verdict.findings if not _NOT_A_PROBLEM.search(finding.correct)]


class FactChecker:

    def __init__(self, llm):
        self.llm = llm

    def review(self, script: DialogueScript) -> List[str]:
        """The script's factual problems; none if the model is unavailable, so a reel is never blocked."""
        try:
            findings = self.find_problems(script)
        except Exception as e:
            log.warning(f"Fact check unavailable ({e}); skipping")
            return []
        log.info(f"Fact check: {len(findings)} problem(s)")
        for f in findings:
            log.info(f"  - {f}")
        return findings

    def find_problems(self, script: DialogueScript) -> List[str]:
        verdict = invoke_with_retry(structured(self.llm, FactCheckVerdict), [
            SystemMessage(content=SYSTEM.format(asker=script.cast[0] if len(script.cast) > 1 else "nobody")),
            HumanMessage(content=REQUEST.format(topic=script.topic, script=_numbered(script))),
        ])
        return real_problems(verdict)
