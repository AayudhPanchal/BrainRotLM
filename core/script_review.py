"""
Deterministic quality checks for a generated DialogueScript.

`find_issues` returns human-readable problems that are fed back to the LLM
as an editor's notes, so a draft can be revised against concrete faults
instead of hoping the next random draft is better.
"""

import ast
import re
from dataclasses import dataclass
from typing import List

from core.script_model import MAX_DIAGRAM_STEPS, DialogueScript, parse_line_numbers

# Languages whose syntax we can verify locally.
_SYNTAX_CHECKERS = {
    "python": lambda code: ast.parse(code),
}

MAX_LINES_PER_VISUAL = 3
MAX_WORDS_PER_VISUAL = 30     # ~11 s at a natural ~2.8 words/s (34 still let a 13 s card through)
MAX_SAME_EMOTION_RUN = 2
MAX_ASKER_SHARE = 0.42        # the asker reacts and questions; explainers carry the content
MAX_ASKER_STATEMENTS = 1      # long non-question asker lines allowed (e.g. the final recap)
ASKER_STATEMENT_WORDS = 12


@dataclass
class ScriptRequirements:
    min_lines: int = 12
    max_lines: int = 18
    min_words: int = 140
    max_words: int = 230
    min_visuals: int = 7
    max_visuals: int = 11
    allow_images: bool = True     # False = drawn visuals only (flow/layers/code/keypoint)


def find_issues(script: DialogueScript, req: ScriptRequirements) -> List[str]:
    issues: List[str] = []
    issues += _length_issues(script, req)
    issues += _visual_issues(script, req)
    issues += _code_issues(script)
    issues += _delivery_issues(script)
    issues += _role_issues(script)
    return issues


def _length_issues(script: DialogueScript, req: ScriptRequirements) -> List[str]:
    out = []
    n, words = len(script.lines), script.word_count
    if n < req.min_lines:
        add = req.min_lines - n + 1
        out.append(f"Only {n} LINE tags: ADD {add} NEW LINE tags (so {n + add} in total). Insert them before "
                   f"the punchline as a concrete example exchange (asker asks, explainer walks through a "
                   f"tiny real case) and a common-mistake exchange. Keep every existing line.")
    elif n > req.max_lines:
        out.append(f"{n} LINE tags is too long; cut to at most {req.max_lines}.")
    if words < req.min_words:
        out.append(f"Only {words} spoken words; the reel needs {req.min_words}-{req.max_words} "
                   f"(about {req.min_words - words} more), mostly in the explainer's lines.")
    elif words > req.max_words:
        out.append(f"{words} spoken words is too long; cut to at most {req.max_words}.")
    long_lines = [i + 1 for i, line in enumerate(script.lines) if len(line.text.split()) > 32]
    if long_lines:
        out.append(f"Lines {long_lines} are over 30 words; split them into shorter exchanges.")
    return out


def _visual_issues(script: DialogueScript, req: ScriptRequirements) -> List[str]:
    out = []
    images = [v for v in script.visuals if v.kind == "image"]
    if images and not req.allow_images:
        out.append(f"{len(images)} image VISUAL(s) used, but this reel allows only drawn visuals: replace each "
                   f"with a flow, layers or keypoint VISUAL that shows the same idea.")
    if len(script.visuals) < req.min_visuals:
        out.append(f"Only {len(script.visuals)} VISUAL tags; add more so there are {req.min_visuals}-{req.max_visuals}.")
    if script.longest_visual_gap > MAX_LINES_PER_VISUAL:
        out.append(f"One VISUAL stays on screen for {script.longest_visual_gap} lines; add a new VISUAL "
                   f"at least every two lines, including near the end.")
    else:
        stale = _longest_visual_words(script)
        if stale > MAX_WORDS_PER_VISUAL:
            out.append(f"One VISUAL stays on screen for about {stale} spoken words (~{stale / 2.8:.0f} s); "
                       f"add another VISUAL inside that stretch.")
    for v in script.visuals:
        if v.kind in ("flow", "layers") and len(v.content.splitlines()) > MAX_DIAGRAM_STEPS:
            out.append(f"A {v.kind} VISUAL has {len(v.content.splitlines())} steps; the card fits "
                       f"{MAX_DIAGRAM_STEPS}. Merge steps or split it into two VISUALs (never drop one).")
        query = re.sub(r"\s+(diagram|flowchart|visualization|infographic|architecture|formula)$", "",
                       v.content.strip(), flags=re.I)
        if v.kind == "image" and v.caption and v.caption.strip().lower() == query.lower():
            out.append(f'Image caption "{v.caption}" is just the search query; write what the viewer learns.')
    return out


def _longest_visual_words(script: DialogueScript) -> int:
    """Most spoken words under a single visual (lines alone can hide long stretches)."""
    starts = sorted({v.line_index for v in script.visuals} | {0}) + [len(script.lines)]
    return max((sum(len(l.text.split()) for l in script.lines[a:b]) for a, b in zip(starts, starts[1:])),
               default=0)


def _code_issues(script: DialogueScript) -> List[str]:
    out = []
    last_code = None
    for v in script.visuals:
        if v.kind == "code":
            last_code = v
            n = len(v.content.splitlines())
            if n < 3:
                out.append("A code VISUAL is only a stub; show real, working code (3-12 lines) or drop it.")
            if n > 12 or any(len(row) > 46 for row in v.content.splitlines()):
                out.append("A code VISUAL is too big for a phone; keep it to 12 lines of at most 44 characters.")
            checker = _SYNTAX_CHECKERS.get(v.lang)
            if checker:
                try:
                    checker(v.content)
                except SyntaxError as e:
                    out.append(f"The {v.lang} code has a syntax error ({e.msg}, line {e.lineno}); fix it.")
        elif v.kind == "highlight":
            if last_code is None:
                out.append("A highlight VISUAL appears before any code VISUAL; put the code first.")
                continue
            n = len(last_code.content.splitlines())
            lines = parse_line_numbers(v.content)
            if not lines or max(lines) > n:
                out.append(f'Highlight lines="{v.content}" do not exist in the {n}-line code above; '
                           f"point at the lines being explained.")
    return out


def _delivery_issues(script: DialogueScript) -> List[str]:
    out = []
    run, prev = 1, None
    for line in script.lines:
        run = run + 1 if line.emotion == prev else 1
        prev = line.emotion
        if run > MAX_SAME_EMOTION_RUN:
            out.append(f'Emotion "{line.emotion}" is used {run} times in a row; vary the delivery.')
            break
    if script.lines and re.search(r"\b(hey guys|welcome back|in this video)\b", script.lines[0].text, re.I):
        out.append("Line one is an intro; open with a hook instead.")
    unspeakable = [i + 1 for i, line in enumerate(script.lines) if _UNSPEAKABLE.search(line.text)]
    if unspeakable:
        out.append(f"Lines {unspeakable} contain code, hex or symbols the voice can't say naturally; "
                   f"write them as spoken words (show the code in a VISUAL instead).")
    return out


# Hex literals, identifiers with underscores/brackets, operators: fine on a card, awkward when spoken.
_UNSPEAKABLE = re.compile(
    r"\b0x[0-9a-f]+\b"        # hex literals
    r"|\w+_\w+"               # snake_case identifiers
    r"|\w+\[\w*\]"            # indexing: arr[i]
    r"|[=<>{}\[\]^/\\]"       # operators and brackets
    r"|\b\w+\(\)"             # calls: foo()
    r"|(?<![\w-])--?[a-z]",   # command-line flags: -b, --no-ff (not 'fast-forward')
    re.I,
)


def _role_issues(script: DialogueScript) -> List[str]:
    """The first cast member asks; if they start explaining, the format falls apart."""
    if len(script.cast) < 2 or not script.lines:
        return []
    asker = script.cast[0]
    asker_lines = [(i, l) for i, l in enumerate(script.lines) if l.speaker == asker]
    share = sum(len(l.text.split()) for _, l in asker_lines) / max(1, script.word_count)
    statements = [i + 1 for i, l in asker_lines
                  if len(l.text.split()) >= ASKER_STATEMENT_WORDS and "?" not in l.text]
    out = []
    if share > MAX_ASKER_SHARE:
        out.append(f"{asker.title()} (the asker) speaks {share:.0%} of the words; keep it under "
                   f"{MAX_ASKER_SHARE:.0%} and let the explainer carry the content.")
    if len(statements) > MAX_ASKER_STATEMENTS:
        out.append(f"{asker.title()} explains things in lines {statements}; the asker should ask, guess "
                   f"wrong or react. Give those explanations to the explainer.")
    return out

