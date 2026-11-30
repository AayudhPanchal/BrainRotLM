"""
Dialogue Writer — turns a topic into a two-character explainer conversation.

Format (brainrot "explainer duo" style): one character is clueless/curious and
drives the questions, the other explains. Each line carries an emotion tag that
the TTS stage uses to shape delivery, and VISUAL tags schedule on-screen images
or code cards at specific points in the conversation.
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
footage, with images and code shown on screen.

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
5. A concrete example (for algorithms: walk through a tiny input).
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

SPOKEN TEXT RULES (the text is read aloud exactly as written):
- Use contractions. Short punchy sentences. Rhetorical questions.
- Spell out numbers ("three", "twenty"), say complexity as "O of n" or "O of n squared".
- Say example inputs out loud: "the array two, seven, eleven, fifteen", never brackets.
- No code, symbols, markdown, emojis, hashtags, stage directions, or parentheses
  inside LINE text. Never write character names as labels inside the text.
- Avoid acronyms unless people normally say them as a word.

VISUALS — add {min_visuals} to {max_visuals} VISUAL tags. A VISUAL appears on screen
when the LINE right after it starts and stays until the next VISUAL.
Put the first VISUAL before line one or two.
- type="image": a 3-5 word image search query for a SPECIFIC diagram, chart,
  formula, flowchart, or infographic, containing the topic's core technical
  term and ending in "diagram", "visualization", "flowchart", "formula", or
  "infographic". Never use character names or vague words.
- type="code": a short code snippet (max 12 lines, max 44 characters per line),
  only when the topic involves programming or algorithms. Use lang="python"
  unless the topic is about another language.

OUTPUT FORMAT — output ONLY this, exactly:

<TITLE>short catchy title, max 6 words</TITLE>
<DIALOGUE>
<VISUAL type="image">binary search halving diagram</VISUAL>
<LINE speaker="{asker}" emotion="confused">...</LINE>
<LINE speaker="{first_explainer}" emotion="annoyed">...</LINE>
<VISUAL type="code" lang="python">
def example():
    return 42
</VISUAL>
<LINE speaker="{first_explainer}" emotion="proud">...</LINE>
...
</DIALOGUE>
"""


@dataclass
class DialogueLine:
    speaker: str
    emotion: str
    text: str


@dataclass
class Visual:
    kind: str          # "image" | "code"
    content: str       # search query, or code source
    line_index: int    # appears when this line starts
    lang: str = "python"


@dataclass
class DialogueScript:
    topic: str
    cast: List[str]
    title: str = ""
    lines: List[DialogueLine] = field(default_factory=list)
    visuals: List[Visual] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(l.text.split()) for l in self.lines)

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
            lines=[DialogueLine(**l) for l in d["lines"]],
            visuals=[Visual(**v) for v in d.get("visuals", [])],
        )

    def pretty(self) -> str:
        visuals_at = {}
        for v in self.visuals:
            visuals_at.setdefault(v.line_index, []).append(v)
        out = [f"# {self.title or self.topic}"]
        for i, line in enumerate(self.lines):
            for v in visuals_at.get(i, []):
                if v.kind == "code":
                    out.append(f"   [CODE {v.lang}]\n" + "\n".join("      " + c for c in v.content.splitlines()))
                else:
                    out.append(f"   [IMAGE] {v.content}")
            out.append(f"{line.speaker.upper():>8} ({line.emotion}): {line.text}")
        return "\n".join(out)


class DialogueWriter:
    """Generates a DialogueScript from a topic with a single LLM call."""

    def __init__(self, llm_provider: LLM, max_attempts: int = 2):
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
        min_visuals: int = 3,
        max_visuals: int = 5,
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

        best: Optional[DialogueScript] = None
        for attempt in range(1, self.max_attempts + 1):
            print(f"  Writing dialogue for '{topic}' (attempt {attempt})...")
            raw = self.llm.invoke([
                SystemMessage(content=system),
                HumanMessage(content=f"Topic: {topic}"),
            ]).content
            script = parse_dialogue(raw, topic, cast)
            print(f"  Parsed {len(script.lines)} lines, {script.word_count} words, {len(script.visuals)} visuals.")
            if best is None or len(script.lines) > len(best.lines):
                best = script
            if len(script.lines) >= max(4, min_lines // 2) and script.word_count >= min_words * 0.6:
                break
        if not best or not best.lines:
            raise RuntimeError("LLM did not return a usable dialogue. Try again or use a stronger model.")
        _ensure_visuals(best, topic)
        return best


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<(LINE|VISUAL)\b([^>]*)>(.*?)</\1\s*>", re.DOTALL | re.IGNORECASE)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*["\']([^"\']*)["\']')
_PLAIN_LINE_RE = re.compile(r"^\s*\**([A-Za-z][A-Za-z .]{1,30}?)\**\s*(?:\(([a-z]+)\))?\s*:\s*(.+)$")


def _resolve_speaker(name: str, cast: List[str]) -> Optional[str]:
    n = name.strip().lower()
    for c in cast:
        if c == n or n.startswith(c) or c in n.split():
            return c
    return None


def _clean_spoken(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    # [laughs] is a stage direction; [2, 7, 11] is spoken content.
    text = re.sub(r"\[([^\]]*)\]", lambda m: m.group(1) if re.search(r"\d", m.group(1)) else " ", text)
    text = re.sub(r"(?<!\*)\*(?!\*)[^*]{1,30}(?<!\*)\*(?!\*)", " ", text)  # *sighs*
    text = re.sub(r"[()*_#`~<>{}|\\]", "", text)
    text = text.replace("&amp;", "and").replace("&", "and")
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip()
    return text


def _clean_code(code: str) -> str:
    lines = [l for l in code.rstrip().splitlines() if not l.strip().startswith("```")]
    while lines and not lines[0].strip():
        lines.pop(0)
    # dedent
    indents = [len(l) - len(l.lstrip()) for l in lines if l.strip()]
    pad = min(indents) if indents else 0
    return "\n".join(l[pad:].rstrip() for l in lines[:16])


def parse_dialogue(raw: str, topic: str, cast: List[str]) -> DialogueScript:
    title_m = re.search(r"<TITLE>\s*(.*?)\s*</TITLE>", raw, re.DOTALL | re.IGNORECASE)
    script = DialogueScript(topic=topic, cast=cast, title=(title_m.group(1).strip() if title_m else topic))

    pending: List[Visual] = []
    last_speaker = None
    for m in _TAG_RE.finditer(raw):
        tag, attrs_raw, body = m.group(1).upper(), m.group(2), m.group(3)
        attrs = {k.lower(): v for k, v in _ATTR_RE.findall(attrs_raw)}
        if tag == "VISUAL":
            kind = attrs.get("type", "image").lower()
            if kind == "code":
                code = _clean_code(body)
                if code:
                    pending.append(Visual("code", code, -1, attrs.get("lang", "python").lower()))
            else:
                query = _clean_spoken(body)
                if query:
                    pending.append(Visual("image", " ".join(query.split()[:7]), -1))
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
        idx = len(script.lines)
        for v in pending:
            v.line_index = idx
            script.visuals.append(v)
        pending = []
        script.lines.append(DialogueLine(speaker, emotion, text))
        last_speaker = speaker

    if not script.lines:
        # Fallback: "NAME: text" or "NAME (emotion): text" plain lines.
        for raw_line in raw.splitlines():
            m = _PLAIN_LINE_RE.match(raw_line)
            if not m:
                continue
            speaker = _resolve_speaker(m.group(1), cast)
            if not speaker:
                continue
            emotion = (m.group(2) or "neutral").lower()
            text = _clean_spoken(m.group(3))
            if text:
                script.lines.append(DialogueLine(speaker, emotion if emotion in EMOTIONS else "neutral", text))
    return script


def _ensure_visuals(script: DialogueScript, topic: str) -> None:
    """Guarantee there's something on screen from the start."""
    if not script.visuals or script.visuals[0].line_index > 1:
        short = " ".join(topic.split()[:4])
        script.visuals.insert(0, Visual("image", f"{short} diagram", 0))
    # Drop visuals that collide on the same line (keep the last one).
    by_line = {}
    for v in script.visuals:
        by_line[v.line_index] = v
    script.visuals = [by_line[k] for k in sorted(by_line)]
