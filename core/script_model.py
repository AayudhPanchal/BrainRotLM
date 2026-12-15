"""
Data model for a dialogue reel script.

A script is a list of spoken lines plus visuals that appear when a given line
starts. It round-trips through JSON (so it can be edited and re-rendered) and
through the LLM's tag markup (so it can be sent back for revision).
"""

import json
from dataclasses import asdict, dataclass, field
from typing import List

EMOTIONS = [
    "neutral", "excited", "confused", "annoyed", "sarcastic",
    "shocked", "proud", "nervous", "deadpan",
]
VISUAL_KINDS = ["image", "code", "highlight", "keypoint", "flow", "layers", "chat", "icons"]
MAX_DIAGRAM_STEPS = 8   # flow/layers cards fit up to 8 rows (OSI has 7)


@dataclass
class DialogueLine:
    speaker: str
    emotion: str
    text: str           # empty = a silent beat: the speaker just stares at the camera


@dataclass
class Visual:
    kind: str           # one of VISUAL_KINDS
    content: str        # image query | code | keypoint text | highlight spec ("3-4") | flow steps (one per line)
    line_index: int     # appears when this line starts
    lang: str = "python"
    caption: str = ""   # image caption


@dataclass
class DialogueScript:
    topic: str
    cast: List[str]
    title: str = ""
    lines: List[DialogueLine] = field(default_factory=list)
    visuals: List[Visual] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(line.text.split()) for line in self.lines)

    @property
    def longest_visual_gap(self) -> int:
        """Most consecutive lines that play under the same visual (incl. the ending)."""
        starts = sorted({v.line_index for v in self.visuals} | {0}) + [len(self.lines)]
        return max(b - a for a, b in zip(starts, starts[1:])) if self.lines else 0

    def without_code(self, unwanted) -> "DialogueScript":
        """The script minus every code visual for which `unwanted(code)` is true, and the
        highlights that walk through it (they would point at code that is no longer shown)."""
        kept, dropping = [], False
        for v in sorted(self.visuals, key=lambda visual: visual.line_index):
            if v.kind == "code":
                dropping = unwanted(v.content)
            elif v.kind != "highlight":
                dropping = False
            if not dropping:
                kept.append(v)
        return DialogueScript(self.topic, self.cast, self.title, list(self.lines), kept)

    def visual_gaps(self, max_lines: int) -> List[range]:
        """Each run of more than `max_lines` lines that plays under one visual, as line indices."""
        starts = sorted({v.line_index for v in self.visuals} | {0}) + [len(self.lines)]
        return [range(a, b) for a, b in zip(starts, starts[1:]) if b - a > max_lines]

    # --- persistence --------------------------------------------------------

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str) -> "DialogueScript":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            topic=d["topic"],
            cast=d["cast"],
            title=d.get("title", ""),
            lines=[DialogueLine(**line) for line in d["lines"]],
            visuals=[Visual(**v) for v in d.get("visuals", [])],
        )

    # --- presentation -----------------------------------------------------------

    def to_markup(self) -> str:
        """The script in the LLM's own tag format (used to ask for revisions)."""
        by_line = {v.line_index: v for v in self.visuals}
        out = [f"<TITLE>{self.title}</TITLE>", "<DIALOGUE>"]
        for i, line in enumerate(self.lines):
            if i in by_line:
                out.append(visual_markup(by_line[i]))
            out.append(f'<LINE speaker="{line.speaker}" emotion="{line.emotion}">{line.text}</LINE>')
        out.append("</DIALOGUE>")
        return "\n".join(out)

    def pretty(self) -> str:
        by_line = {v.line_index: v for v in self.visuals}
        out = [f"# {self.title or self.topic}"]
        for i, line in enumerate(self.lines):
            v = by_line.get(i)
            if v and v.kind == "code":
                out.append(f"   [CODE {v.lang}]\n" + "\n".join("      " + c for c in v.content.splitlines()))
            elif v and v.kind == "image":
                out.append(f"   [IMAGE] {v.content}" + (f"  — \"{v.caption}\"" if v.caption else ""))
            elif v:
                out.append(f"   [{v.kind.upper()}] " + v.content.replace("\n", " | "))
            out.append(f"{line.speaker.upper():>8} ({line.emotion}): {line.text}")
        return "\n".join(out)


def visual_markup(v: Visual) -> str:
    """One visual as the LLM's VISUAL tag."""
    if v.kind == "image":
        return f'<VISUAL type="image" caption="{v.caption}">{v.content}</VISUAL>'
    if v.kind == "code":
        return f'<VISUAL type="code" lang="{v.lang}">\n{v.content}\n</VISUAL>'
    if v.kind == "highlight":
        return f'<VISUAL type="highlight" lines="{v.content}"></VISUAL>'
    if v.kind in ("chat", "icons"):
        return f'<VISUAL type="{v.kind}">\n{v.content}\n</VISUAL>'
    if v.kind in ("flow", "layers"):
        return f'<VISUAL type="{v.kind}" caption="{v.caption}">\n{v.content}\n</VISUAL>'
    return f'<VISUAL type="keypoint">{v.content}</VISUAL>'


def numbered_for_review(script: DialogueScript) -> str:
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


def parse_line_numbers(spec: str) -> List[int]:
    """'2-4, 7' -> [2, 3, 4, 7]."""
    out: List[int] = []
    for part in spec.replace(" ", "").split(","):
        if "-" in part:
            a, _, b = part.partition("-")
            if a.isdigit() and b.isdigit():
                out.extend(range(int(a), int(b) + 1))
        elif part.isdigit():
            out.append(int(part))
    return [n for n in out if n > 0]
