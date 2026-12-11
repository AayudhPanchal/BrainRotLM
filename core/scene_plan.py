"""
Scene planning: the script turned into one directed beat per line.

The writer decides WHAT is said and how it feels (speaker, text, emotion, visuals).
The plan decides how each beat is PERFORMED and SHOT:

    speaker         who talks, their expression (the line's emotion) and gesture
    listeners       how everyone else reacts, and with what gesture
    framing         "two_shot" (both on stage), "punch_in" (the speaker jumps at the camera)
                    or "close_up" (a slow push in on a silent stare)
    sound           a sound effect that lands with the line ("boom"), or None
    visual          the card that appears as the line starts, if any
    emphasis        the line's key terms (from the topic and the on-screen text), which the
                    captions colour so the important words jump out
    estimated time  for previews and pacing checks, before any audio exists

The animator, the captions and the renderer read the plan instead of re-deriving these
choices, so one place decides the performance, and the plan is saved next to the script
(outputs/<topic>_scenes.json) where it can be inspected.
"""

import json
import re
from dataclasses import asdict, dataclass
from typing import FrozenSet, List, Optional, Tuple

from core.script_model import DialogueScript

# The gesture each emotion suggests while speaking.
SPEAKING_GESTURES = {
    "neutral": "explain", "excited": "raise", "shocked": "raise", "confused": "shrug",
    "annoyed": "cross", "sarcastic": "shrug", "proud": "point", "nervous": "rest", "deadpan": "explain",
}
# How a listener reacts to the speaker's emotion.
LISTENER_REACTIONS = {
    "neutral": "neutral", "excited": "deadpan", "shocked": "proud", "confused": "sarcastic",
    "annoyed": "nervous", "sarcastic": "annoyed", "proud": "confused", "nervous": "confused",
    "deadpan": "annoyed",
}
# Where a character's own temperament overrides the reaction above: (listener, speaker's emotion).
PERSONAL_REACTIONS = {
    ("gull", "deadpan"): "neutral", ("gull", "sarcastic"): "nervous",
    ("michael", "neutral"): "confused", ("michael", "annoyed"): "nervous", ("michael", "proud"): "proud",
    ("dwight", "excited"): "annoyed", ("dwight", "confused"): "annoyed", ("dwight", "proud"): "sarcastic",
    ("jim", "excited"): "deadpan", ("jim", "annoyed"): "proud", ("jim", "shocked"): "deadpan",
    ("pam", "excited"): "neutral", ("pam", "annoyed"): "nervous", ("pam", "confused"): "neutral",
    ("oscar", "excited"): "sarcastic", ("oscar", "annoyed"): "deadpan", ("oscar", "neutral"): "proud",
    ("creed", "shocked"): "neutral", ("creed", "confused"): "confused", ("creed", "annoyed"): "proud",
}
LISTENER_GESTURES = {"annoyed": "cross", "deadpan": "cross", "sarcastic": "cross"}
PUNCH_IN_EMOTIONS = {"shocked", "excited"}
BOOM_EMOTIONS = {"shocked"}
SPOKEN_WORDS_PER_SECOND = 2.7     # measured: 139 words took 51.6 s in the voiced ChatGPT reel

TWO_SHOT, PUNCH_IN, CLOSE_UP = "two_shot", "punch_in", "close_up"
SILENT_BEAT_SECONDS = 2.6     # how long a wordless stare lasts

MIN_KEY_TERM_LETTERS = 4
MAX_EMPHASIS_PER_LINE = 3     # more than this and nothing stands out
COMMON_WORDS = frozenset(
    "about after again also because been before being between both does doing down during each "
    "every from have having here into just like make many more most much only other over same "
    "should some such than that their them then there these they this those through under until "
    "very what when where which while will with would your actually really thing things work works "
    "know mean yeah okay".split())


@dataclass(frozen=True)
class Scene:
    index: int
    speaker: str
    text: str
    emotion: str
    gesture: str
    listener_reaction: str
    listener_gesture: str
    framing: str
    sound: Optional[str]
    visual: Optional[str]
    emphasis: Tuple[str, ...]      # normalised key terms spoken in this line (see normalize_word)
    estimated_seconds: float


def plan_scenes(script: DialogueScript) -> List[Scene]:
    visual_at = {v.line_index: v.kind for v in script.visuals}
    terms = key_terms(script)
    return [_scene(index, line, visual_at.get(index), terms) for index, line in enumerate(script.lines)]


def plan_lines(lines) -> List[Scene]:
    """A plan for bare lines (anything with speaker, emotion and text): no visuals, no emphasis."""
    return [_scene(index, line, None, frozenset()) for index, line in enumerate(lines)]


def key_terms(script: DialogueScript) -> FrozenSet[str]:
    """The words worth emphasising: content words of the topic and of the text shown on screen.
    Picture descriptions and code are left out: they are not shown as words."""
    sources = [script.topic, script.title]
    for visual in script.visuals:
        sources.append(visual.caption)
        if visual.kind in ("keypoint", "flow", "layers"):
            sources.append(visual.content)
    return frozenset(word for text in sources for word in content_words(text))


def content_words(text: str) -> List[str]:
    words = (normalize_word(word) for word in text.split())
    return [word for word in words if len(word) >= MIN_KEY_TERM_LETTERS and word not in COMMON_WORDS]


def normalize_word(word: str) -> str:
    """Lower-case letters and digits only, with a plural 's' dropped: "Tokens," -> "token"."""
    word = re.sub(r"[^a-z0-9]", "", word.lower())
    if len(word) > MIN_KEY_TERM_LETTERS and word.endswith("s"):
        return word[:-1]
    return word


def _scene(index: int, line, visual: Optional[str], terms: FrozenSet[str]) -> Scene:
    reaction = LISTENER_REACTIONS.get(line.emotion, "neutral")
    spoken_terms = list(dict.fromkeys(word for word in content_words(line.text) if word in terms))
    most_specific = sorted(spoken_terms, key=len, reverse=True)[:MAX_EMPHASIS_PER_LINE]
    return Scene(
        index=index,
        speaker=line.speaker,
        text=line.text,
        emotion=line.emotion,
        gesture=_speaking_gesture(line.emotion, index),
        listener_reaction=reaction,
        listener_gesture=LISTENER_GESTURES.get(reaction, "rest"),
        framing=_framing(line),
        sound="boom" if is_silent_beat(line) or line.emotion in BOOM_EMOTIONS else None,
        visual=visual,
        emphasis=tuple(word for word in spoken_terms if word in most_specific),
        estimated_seconds=(SILENT_BEAT_SECONDS if is_silent_beat(line)
                           else round(len(line.text.split()) / SPOKEN_WORDS_PER_SECOND, 2)),
    )


def is_silent_beat(line) -> bool:
    return not line.text.strip()


def _framing(line) -> str:
    if is_silent_beat(line):
        return CLOSE_UP
    return PUNCH_IN if line.emotion in PUNCH_IN_EMOTIONS else TWO_SHOT


def reaction_of(listener: str, scene: Scene) -> str:
    """How this particular listener takes the line."""
    return PERSONAL_REACTIONS.get((listener, scene.emotion), scene.listener_reaction)


def _speaking_gesture(emotion: str, index: int) -> str:
    """The emotion's gesture; plain explaining lines alternate between an open palm and pointing."""
    gesture = SPEAKING_GESTURES.get(emotion, "explain")
    if gesture == "explain" and index % 2:
        return "point"
    return gesture


def save_plan(scenes: List[Scene], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(scene) for scene in scenes], f, indent=2, ensure_ascii=False)
