"""
Independent technical review of a script's facts.

The writer's own revision loop fixes structure (length, pacing, code
validity); this is a separate call with a strict reviewer persona that only
looks for things a senior engineer would object to: wrong facts, wrong
complexities, misleading simplifications, code that doesn't do what the
narration says. Findings are fed back into the writer's revision loop as
editor's notes. Fails open (returns no findings) if the LLM is unavailable.
"""

import logging
import re
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage

from core.script_model import DialogueScript
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

SYSTEM = """\
You are a senior software engineer and CS educator reviewing a short explainer
script before it is published to thousands of developers. Flag only things a
knowledgeable viewer would call WRONG — not missing nuance, simplifications that
are still true, style, jokes or character voice. Analogies are fine as long as
they don't teach something false.

The script is a conversation: {asker} is the ASKER, whose wrong guesses and
naive questions are deliberate. Do NOT flag an asker line just because it is
wrong; flag it only if the explainer never corrects it.

Check every number, complexity (O of ...), and every on-screen VISUAL text and
code especially carefully: viewers screenshot those."""

REQUEST = """\
Topic: {topic}

Script (spoken lines, plus on-screen visuals):
{script}

List every technical problem: a wrong fact, wrong complexity or number, a
misleading simplification that would make a viewer believe something false,
code that is wrong or doesn't match what is said, or a caption/keypoint that is
inaccurate. One problem per line, in this exact form:
LINE <number>: <what is wrong> -> <the correct version>
or, for on-screen text:
VISUAL <number>: <what is wrong> -> <the correct version>
Go through EVERY line and EVERY visual. Reply NONE only if all are correct."""


def _numbered(script: DialogueScript) -> str:
    """Spoken lines, then on-screen text as its own numbered section (easy to skim past otherwise)."""
    rows = ["SPOKEN LINES:"] + [f"LINE {i + 1} {line.speaker}: {line.text}" for i, line in enumerate(script.lines)]
    rows += ["", "ON-SCREEN TEXT (cards, captions, code):"]
    for k, v in enumerate(script.visuals, 1):
        if v.kind == "flow":
            text = f"{v.caption}: " + " -> ".join(v.content.splitlines())
        elif v.kind == "layers":
            text = f"{v.caption} (top to bottom): " + " / ".join(v.content.splitlines())
        else:
            text = v.content if v.kind in ("code", "keypoint") else f"{v.caption} (image)"
        if v.kind == "highlight":
            continue
        rows.append(f"VISUAL {k} [{v.kind}, shown at line {v.line_index + 1}]: " + text.replace("\n", " | "))
    return "\n".join(rows)


def parse_findings(answer: str) -> List[str]:
    findings = []
    for row in answer.splitlines():
        row = row.strip().lstrip("-*• ").strip()
        if re.match(r"^(LINE|VISUAL)\s*\d*\s*:", row, re.I) and "->" in row:
            findings.append(f"Fact check — {row}")
    return findings


class FactChecker:

    def __init__(self, llm):
        self.llm = llm

    def review(self, script: DialogueScript) -> List[str]:
        try:
            answer = invoke_with_retry(self.llm, [
                SystemMessage(content=SYSTEM.format(asker=script.cast[0] if len(script.cast) > 1 else "nobody")),
                HumanMessage(content=REQUEST.format(topic=script.topic, script=_numbered(script))),
            ]).content or ""
        except Exception as e:
            log.warning(f"Fact check unavailable ({e}); skipping")
            return []
        findings = parse_findings(answer)
        log.info(f"Fact check: {len(findings)} problem(s)")
        for f in findings:
            log.info(f"  - {f}")
        return findings
