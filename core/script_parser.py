"""
Parse the LLM's tagged output into a DialogueScript.

Handles <LINE>/<VISUAL> tags (including self-closing visuals), falls back to
"NAME: text" lines for models that ignore the format, and cleans text for its
destination: spoken text must be TTS-safe, on-screen text keeps its symbols.
"""

import re
from typing import List, Optional

from core.script_model import EMOTIONS, VISUAL_KINDS, DialogueLine, DialogueScript, Visual


# Matches <LINE ...>text</LINE>, <VISUAL ...>body</VISUAL> and self-closing <VISUAL .../>.
_TAG_RE = re.compile(r"<(LINE|VISUAL)\b([^>]*?)(?:/>|>(.*?)</\1\s*>)", re.DOTALL | re.IGNORECASE)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*["\']([^"\']*)["\']')
_PLAIN_LINE_RE = re.compile(r"^\s*\**([A-Za-z][A-Za-z .]{1,30}?)\**\s*(?:\(([a-z]+)\))?\s*:\s*(.+)$")


def _resolve_speaker(name: str, cast: List[str]) -> Optional[str]:
    n = name.strip().lower()
    for c in cast:
        if c == n or n.startswith(c) or c in n.split():
            return c
    return None


# Typographic characters LLMs like to emit -> plain equivalents (TTS- and console-safe).
_UNICODE_PUNCT = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": " - ",
    "‘": "'", "’": "'", "“": '"', "”": '"', "…": "...", " ": " ",
})


# Symbols a TTS would read badly (or not at all) -> spoken words.
_SPOKEN_SYMBOLS = [
    (re.compile(r"\s*(→|->|=>|⟶)\s*"), ", then "),
    (re.compile(r"\s*&\s*"), " and "),
    (re.compile(r"(\d)\s*%"), r"\1 percent"),
    (re.compile(r"\s*\+\s*"), " plus "),
    (re.compile(r"\s+=\s+"), " equals "),
]


def _speak_symbols(text: str) -> str:
    for pattern, spoken in _SPOKEN_SYMBOLS:
        text = pattern.sub(spoken, text)
    return text


def _normalize(text: str) -> str:
    return text.translate(_UNICODE_PUNCT)


def _speak_big_o(text: str) -> str:
    """'O(n^2)' -> 'O of n squared', 'O(log n)' -> 'O of log n' (before parentheses get stripped)."""
    def say(m):
        inner = m.group(1).replace("^2", " squared").replace("^3", " cubed").replace("*", " times ")
        return "O of " + re.sub(r"\s+", " ", inner).strip()
    return re.sub(r"\bO\(([^)]{1,20})\)", say, text)


def clean_spoken(text: str) -> str:
    """Make LINE text safe for TTS: no markup, stage directions or symbols."""
    text = _normalize(text)
    text = _speak_big_o(text)
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    # [laughs] is a stage direction; [2, 7, 11] is spoken content.
    text = re.sub(r"\[([^\]]*)\]", lambda m: m.group(1) if re.search(r"\d", m.group(1)) else " ", text)
    text = re.sub(r"(?<!\*)\*(?!\*)[^*]{1,30}(?<!\*)\*(?!\*)", " ", text)  # *sighs*
    text = _speak_symbols(text.replace("&amp;", "&"))   # before '<>' are stripped, so '->' survives
    text = re.sub(r"[()*_#`~<>{}|\\]", "", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip().strip('"').strip()


def _clean_display(text: str) -> str:
    """Make on-screen text tidy; unlike spoken text, symbols are kept."""
    rows = [re.sub(r"[*_#`]", "", row).strip() for row in _normalize(text).strip().splitlines()]
    return "\n".join(row for row in rows if row)


def _clean_code(code: str) -> str:
    lines = [l for l in code.rstrip().splitlines() if not l.strip().startswith("```")]
    while lines and not lines[0].strip():
        lines.pop(0)
    indents = [len(l) - len(l.lstrip()) for l in lines if l.strip()]
    pad = min(indents) if indents else 0
    return "\n".join(l[pad:].rstrip() for l in lines[:16])


def _parse_visual(attrs: dict, body: str) -> Optional[Visual]:
    kind = attrs.get("type", "image").lower()
    if kind not in VISUAL_KINDS:
        kind = "image"
    if kind == "code":
        code = _clean_code(body)
        return Visual("code", code, -1, lang=attrs.get("lang", "python").lower()) if code else None
    if kind == "highlight":
        spec = attrs.get("lines", "") or body.strip()
        return Visual("highlight", spec, -1) if re.search(r"\d", spec) else None
    if kind == "keypoint":
        text = _clean_display(body)
        return Visual("keypoint", text, -1) if text else None
    if kind in ("flow", "layers"):
        # one step per line, or a single line using arrows: "A -> B -> C"
        # Models sometimes wrap steps in invented tags (<STEP>...</STEP>): treat any tag as a separator.
        body = re.sub(r"<\s*/?\s*[A-Za-z][^>]*>", "\n", body)
        raw_steps = re.split(r"\s*(?:->|→|=>|⟶)\s*|\n", _clean_display(body))
        steps = [re.sub(r"^\s*\d+[.)]\s*", "", s).strip() for s in raw_steps]
        steps = [s for s in steps if s][:6]
        caption = _clean_display(attrs.get("caption", ""))
        return Visual(kind, "\n".join(steps), -1, caption=caption) if len(steps) >= 2 else None
    query = clean_spoken(body)
    # Captions often echo the search query; drop a search-only suffix word if a real label remains.
    caption = _clean_display(attrs.get("caption", ""))
    trimmed = re.sub(r"\s+(diagram|flowchart|visualization|infographic|architecture|formula)$", "",
                     caption, flags=re.IGNORECASE)
    if len(trimmed.split()) >= 2:
        caption = trimmed
    return Visual("image", " ".join(query.split()[:7]), -1, caption=caption) if query else None


def parse_dialogue(raw: str, topic: str, cast: List[str]) -> DialogueScript:
    title_m = re.search(r"<TITLE>\s*(.*?)\s*</TITLE>", raw, re.DOTALL | re.IGNORECASE)
    script = DialogueScript(topic=topic, cast=cast, title=(title_m.group(1).strip() if title_m else topic))

    pending: Optional[Visual] = None  # visual waiting for the next line
    last_speaker = None
    for m in _TAG_RE.finditer(raw):
        tag, attrs_raw, body = m.group(1).upper(), m.group(2), m.group(3) or ""
        attrs = {k.lower(): v for k, v in _ATTR_RE.findall(attrs_raw)}

        if tag == "VISUAL":
            pending = _parse_visual(attrs, body) or pending  # if two in a row, the last wins
            continue

        text = clean_spoken(body)
        if not text:
            continue
        speaker = _resolve_speaker(attrs.get("speaker", ""), cast)
        if speaker is None:  # unknown label: alternate
            speaker = cast[1] if len(cast) > 1 and last_speaker == cast[0] else cast[0]
        emotion = attrs.get("emotion", "neutral").lower()
        if emotion not in EMOTIONS:
            emotion = "neutral"

        if pending:
            pending.line_index = len(script.lines)
            script.visuals.append(pending)
            pending = None
        script.lines.append(DialogueLine(speaker, emotion, text))
        last_speaker = speaker

    if not script.lines:
        script.lines = _parse_plain_lines(raw, cast)
    return script


def _parse_plain_lines(raw: str, cast: List[str]) -> List[DialogueLine]:
    """Fallback for models that ignore the tags: 'NAME: text' / 'NAME (emotion): text'."""
    lines = []
    for raw_line in raw.splitlines():
        m = _PLAIN_LINE_RE.match(raw_line)
        speaker = _resolve_speaker(m.group(1), cast) if m else None
        if not speaker:
            continue
        emotion = (m.group(2) or "neutral").lower()
        text = clean_spoken(m.group(3))
        if text:
            lines.append(DialogueLine(speaker, emotion if emotion in EMOTIONS else "neutral", text))
    return lines
