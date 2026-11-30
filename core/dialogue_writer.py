"""
Dialogue Writer — turns a topic into a two-character explainer conversation.

Format (brainrot "explainer duo" style): one character is clueless/curious and
drives the questions, the other explains. Each line carries an emotion tag
that the TTS stage uses to shape delivery, and VISUAL tags schedule on-screen
graphics at specific points in the conversation:

    image      web diagram + caption
    code       code snippet in an editor window
    highlight  the last code snippet again, with the lines being discussed lit up
    keypoint   big takeaway text ("O(n) time · O(n) space")
"""

import json
import re
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from contracts.llm_contract import LLM

EMOTIONS = [
    "neutral", "excited", "confused", "annoyed", "sarcastic",
    "shocked", "proud", "nervous", "deadpan",
]
VISUAL_KINDS = ["image", "code", "highlight", "keypoint"]
MAX_LINES_PER_VISUAL = 3   # retry the script if one visual would stay up longer than this

# How each character behaves in a conversation. The first cast member is the
# "asker"; everyone else explains. Personas are written so either role works.
DIALOGUE_PERSONAS = {
    "michael": (
        "Michael Scott: the regional manager who thinks he already knows "
        "everything. Confidently wrong, gets hyped easily, makes awkward "
        "analogies about the office, friendship, or improv, and loves to take "
        "credit once he finally gets it."
    ),
    "dwight": (
        "Dwight Schrute: intense, competitive know-it-all. Corrects people with "
        "brutal precision, treats every topic like a survival skill, and "
        "occasionally mentions beets, the farm, karate, or being assistant "
        "to the regional manager. Condescending but genuinely accurate."
    ),
    "jim": (
        "Jim Halpert: dry, sarcastic, and actually smart. Explains things in "
        "the simplest possible way, teases the other person, and lands "
        "understated jokes."
    ),
    "creed": (
        "Creed Bratton: says bizarre, shady non-sequiturs about his past, but "
        "every so often drops a surprisingly sharp, correct insight."
    ),
}

SYSTEM_PROMPT = """\
You write viral short-form explainer reels (TikTok / Instagram Reels) in the
"two characters explain a topic" brainrot format. The video is a conversation
between characters from The Office, voiced by text-to-speech, over gameplay
footage, with diagrams, code and key takeaways shown on screen.

Topics are anything in computer science: algorithms and data structures,
coding interview problems, programming languages, operating systems,
networking, databases, distributed systems and system design, computer
architecture, compilers, security, machine learning and AI, and more.
Be technically accurate — viewers are developers and students.

CAST:
{cast_block}

ROLES:
- {asker} is the ASKER: curious, confused, or confidently wrong. Drives the
  conversation with questions, bad guesses, and reactions. Gets it by the end.
- {explainers} {explainer_verb} the EXPLAINER: teaches the topic accurately,
  in character, with a vivid analogy and a concrete example.

STRUCTURE (keep it moving — no intros, no "hey guys"):
1. Hook — line one is a dramatic question, wrong claim, or bold statement.
2. The explainer reacts and gives the one-sentence core idea.
3. An analogy that makes it click.
4. How it actually works, step by step, with the asker interrupting.
5. A concrete example: for an algorithm, walk through a tiny input; for a
   system or protocol, follow one request, packet, query or process step by step.
6. Why it matters / complexity / the common mistake or interview tip.
7. Punchline — a funny closing line or callback.

LENGTH: {min_lines} to {max_lines} lines, {min_words} to {max_words} words total.
Each line is 4 to 30 words. Alternate speakers; the explainer may take two
lines in a row only when the asker would naturally stay quiet.

EMOTION — every line has one emotion from: {emotions}.
The voice actor is a TTS model that can ONLY hear the words, so put the
emotion INTO the words:
- excited/shocked: exclamations, "Wait, what?!", "No way!", "Oh, that's genius!"
- confused: questions, "Hold on...", "So you're saying...?"
- annoyed/sarcastic: "Oh my god.", "Obviously.", "Wow. Groundbreaking."
- nervous: hesitations with "um", trailing "..."
Vary emotions across the conversation; never use the same one three times in a row.

SPOKEN TEXT RULES (LINE text is read aloud exactly as written):
- Use contractions. Short punchy sentences. Rhetorical questions.
- Spell out numbers ("three", "twenty"), say complexity as "O of n" or "O of n squared".
- Say example inputs out loud: "the array two, seven, eleven, fifteen", never brackets.
- No code, symbols, markdown, emojis, hashtags, stage directions, or parentheses
  inside LINE text. Never write character names as labels inside the text.
- Avoid acronyms unless people normally say them as a word.

VISUALS — the screen must never feel stale. Add {min_visuals} to {max_visuals}
VISUAL tags spread evenly from the first line to the LAST line: put one before
line one, then a new one at least every two lines (pattern: VISUAL, LINE, LINE,
VISUAL, LINE, LINE, ...). Never let more than two lines pass without a new
VISUAL, including at the end. A VISUAL appears when the LINE right after it
starts and stays until the next VISUAL.
Mix the types so the viewer always sees what is being said:
- type="image" caption="...": the caption is a 2-5 word on-screen label saying
  what the viewer learns from the picture (e.g. "Root -> TLD -> Authoritative"),
  never a copy of the search query. The body is a 3-5 word image search query
  for a SPECIFIC diagram, chart, formula, flowchart, architecture diagram, or
  infographic. It must contain the topic's core technical term and end in
  "diagram", "visualization", "flowchart", "formula", "architecture", or
  "infographic". Never use character names or vague words.
- type="code" lang="python": a short snippet (max 12 lines, max 44 characters
  per line) — only when code genuinely makes the idea clearer. Pick the
  natural language: python, javascript, java, cpp, c, go, rust, sql, bash...
- type="highlight" lines="3-4": re-shows the most recent code with those line
  numbers highlighted, while those lines are being explained. Use two or three
  of these after a code visual to walk through it. Body is empty.
- type="keypoint": a big on-screen takeaway. First line is a headline of at
  most 6 words; up to 3 more short bullet lines may follow. Write it like a
  slide, not speech: use digits and symbols ("O(n) time · O(n) space",
  "~100,000x slower than RAM").
Choose the mix that best explains THIS topic:
- Algorithms, data structures, coding problems, language features:
  2-3 images, 1 code, 2-3 highlights, 1-2 keypoints.
- Systems, networking, hardware, theory, ML concepts, system design:
  mostly diagrams (images), plus 2-3 keypoints for steps, trade-offs or
  numbers. Only show code if it is REAL and useful (a real command like
  "dig example.com", a real SQL query, a real config) — otherwise no code.
Never invent placeholder or toy code that doesn't actually do the thing.

OUTPUT FORMAT — output ONLY this, exactly:

<TITLE>short catchy title, max 5 words</TITLE>
<DIALOGUE>
<VISUAL type="image" caption="Halving the search space">binary search halving diagram</VISUAL>
<LINE speaker="{asker}" emotion="confused">...</LINE>
<LINE speaker="{first_explainer}" emotion="annoyed">...</LINE>
<VISUAL type="code" lang="python">
def example(nums):
    total = 0
    for n in nums:
        total += n
    return total
</VISUAL>
<LINE speaker="{first_explainer}" emotion="proud">...</LINE>
<VISUAL type="highlight" lines="3-4"></VISUAL>
<LINE speaker="{asker}" emotion="shocked">...</LINE>
<VISUAL type="keypoint">O(n) time
One pass through the list</VISUAL>
<LINE speaker="{first_explainer}" emotion="deadpan">...</LINE>
...
</DIALOGUE>

FINAL CHECK before you answer — fix the script if any of these fail:
- {min_lines} to {max_lines} LINE tags and {min_words} to {max_words} spoken words.
- {min_visuals} to {max_visuals} VISUAL tags, never more than two LINEs in a row without one.
- The facts are correct and the last line is a punchline.
"""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DialogueLine:
    speaker: str
    emotion: str
    text: str


@dataclass
class Visual:
    kind: str           # one of VISUAL_KINDS
    content: str        # image search query | code | keypoint text | highlight spec ("3-4")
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


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

class DialogueWriter:
    """Generates a DialogueScript from a topic with a single LLM call."""

    def __init__(self, llm_provider: LLM, max_attempts: int = 3):
        self.llm = llm_provider.get_model()
        self.max_attempts = max_attempts

    def generate(
        self,
        topic: str,
        cast: List[str],
        min_lines: int = 12,
        max_lines: int = 18,
        min_words: int = 140,
        max_words: int = 230,
        min_visuals: int = 7,
        max_visuals: int = 11,
    ) -> DialogueScript:
        cast = [c.lower() for c in cast]
        unknown = [c for c in cast if c not in DIALOGUE_PERSONAS]
        if unknown:
            raise KeyError(f"Unknown cast member(s) {unknown}. Available: {list(DIALOGUE_PERSONAS)}")
        if len(cast) < 2:
            raise ValueError("A dialogue needs at least two cast members.")

        asker, explainers = cast[0], cast[1:]
        system = SYSTEM_PROMPT.format(
            cast_block="\n".join(f"- {DIALOGUE_PERSONAS[c]}" for c in cast),
            asker=asker,
            explainers=" and ".join(explainers),
            explainer_verb="is" if len(explainers) == 1 else "are",
            first_explainer=explainers[0],
            min_lines=min_lines, max_lines=max_lines,
            min_words=min_words, max_words=max_words,
            min_visuals=min_visuals, max_visuals=max_visuals,
            emotions=", ".join(EMOTIONS),
        )

        def quality(s: DialogueScript) -> float:
            return len(s.lines) + 0.5 * len(s.visuals) - 2 * max(0, s.longest_visual_gap - MAX_LINES_PER_VISUAL)

        best: Optional[DialogueScript] = None
        for attempt in range(1, self.max_attempts + 1):
            print(f"  Writing dialogue for '{topic}' (attempt {attempt})...")
            raw = self.llm.invoke([
                SystemMessage(content=system),
                HumanMessage(content=f"Topic: {topic}"),
            ]).content
            if not raw or not raw.strip():
                print("  LLM returned an empty response, retrying...")
                continue
            script = parse_dialogue(raw, topic, cast)
            print(f"  Parsed {len(script.lines)} lines, {script.word_count} words, {len(script.visuals)} visuals "
                  f"(longest stretch without a new visual: {script.longest_visual_gap} lines).")
            if best is None or quality(script) > quality(best):
                best = script
            good_length = len(script.lines) >= min_lines - 2 and script.word_count >= min_words * 0.8
            good_visuals = (len(script.visuals) >= min_visuals - 1
                            and script.longest_visual_gap <= MAX_LINES_PER_VISUAL)
            if good_length and good_visuals:
                break

        if not best or not best.lines:
            raise RuntimeError("LLM did not return a usable dialogue. Try again or use a stronger model.")
        _ensure_opening_visual(best)
        return best


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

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


def _normalize(text: str) -> str:
    return text.translate(_UNICODE_PUNCT)


def _speak_big_o(text: str) -> str:
    """'O(n^2)' -> 'O of n squared', 'O(log n)' -> 'O of log n' (before parentheses get stripped)."""
    def say(m):
        inner = m.group(1).replace("^2", " squared").replace("^3", " cubed").replace("*", " times ")
        return "O of " + re.sub(r"\s+", " ", inner).strip()
    return re.sub(r"\bO\(([^)]{1,20})\)", say, text)


def _clean_spoken(text: str) -> str:
    """Make LINE text safe for TTS: no markup, stage directions or symbols."""
    text = _normalize(text)
    text = _speak_big_o(text)
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    # [laughs] is a stage direction; [2, 7, 11] is spoken content.
    text = re.sub(r"\[([^\]]*)\]", lambda m: m.group(1) if re.search(r"\d", m.group(1)) else " ", text)
    text = re.sub(r"(?<!\*)\*(?!\*)[^*]{1,30}(?<!\*)\*(?!\*)", " ", text)  # *sighs*
    text = re.sub(r"[()*_#`~<>{}|\\]", "", text)
    text = text.replace("&amp;", "and").replace("&", "and")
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
    query = _clean_spoken(body)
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

        text = _clean_spoken(body)
        if not text:
            continue
        speaker = _resolve_speaker(attrs.get("speaker", ""), cast)
        if speaker is None:  # unknown label: alternate
            speaker = cast[1] if last_speaker == cast[0] else cast[0]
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
        text = _clean_spoken(m.group(3))
        if text:
            lines.append(DialogueLine(speaker, emotion if emotion in EMOTIONS else "neutral", text))
    return lines


def _ensure_opening_visual(script: DialogueScript) -> None:
    """The hook needs something on screen from the very first frame."""
    if not script.visuals or script.visuals[0].line_index > 0:
        script.visuals.insert(0, Visual("keypoint", script.title or script.topic, 0))
