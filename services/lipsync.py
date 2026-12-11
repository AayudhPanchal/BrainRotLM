"""
Viseme lip-sync from word timings (no extra model needed).

Each spoken word is turned into a sequence of mouth shapes from its letters,
spread across the word's actual duration:

    closed  m b p      (lips together) — also every pause between words
    round   o u w q    ("oo", "oh")
    wide    a          ("ah")
    smile   e i y      ("ee": lips stretched, teeth showing)
    teeth   f v        (upper teeth on the lower lip)
    small   everything else (most consonants)

Consecutive identical shapes merge, and very short segments are folded into
their neighbour so the mouth never flickers faster than MIN_SHAPE_SECONDS.
The renderer overlays one sprite per shape during its time windows.

With the voice track available, mouth_timeline_from_audio makes openness
follow the actual loudness frame by frame (quiet = closed, loud = wide) and
uses the letters only to choose round vs open and to close on m/b/p.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

SHAPES = ("small", "wide", "round", "smile", "teeth")      # "closed" is the base sprite (no overlay)
MIN_SHAPE_SECONDS = 0.06

_LETTER_SHAPE = {**{c: "closed" for c in "mbp"}, **{c: "round" for c in "ouwq"}, "a": "wide",
                 **{c: "smile" for c in "eiy"}, **{c: "teeth" for c in "fv"}}


@dataclass(frozen=True)
class Lips:
    """How the lips are held, for mouths that move smoothly between shapes. Both are 0 to 1."""
    open: float = 0.0       # shut .. wide open
    stretch: float = 0.6    # puckered .. stretched


LIPS_FOR_SHAPE = {
    "closed": Lips(0.0, 0.6), "small": Lips(0.35, 0.55), "wide": Lips(0.9, 0.7),
    "round": Lips(0.6, 0.1), "smile": Lips(0.4, 0.95), "teeth": Lips(0.15, 0.65),
}


def blended(shapes: Sequence[str], weights: Sequence[float], openness: float = 1.0) -> Lips:
    """The weighted average of several mouth shapes, opened `openness` of the way.
    Rounded, so that drawings can be reused."""
    def average(values) -> float:
        return sum(value * weight for value, weight in zip(values, weights)) / sum(weights)

    held = [LIPS_FOR_SHAPE[shape] for shape in shapes]
    return Lips(open=round(average(lips.open for lips in held) * openness, 1),
                stretch=round(average(lips.stretch for lips in held), 1))


def word_shapes(word: str) -> List[str]:
    """Letter-level mouth shapes for one word, with repeats merged."""
    letters = re.sub(r"[^a-z]", "", word.lower())
    shapes: List[str] = []
    for ch in letters:
        shape = _LETTER_SHAPE.get(ch, "small")
        if not shapes or shapes[-1] != shape:
            shapes.append(shape)
    return shapes or ["small"]


def mouth_timeline(words) -> Dict[str, List[Tuple[float, float]]]:
    """{shape: [(start, end), ...]} for the open shapes; anything not covered is 'closed'."""
    timeline: Dict[str, List[Tuple[float, float]]] = {s: [] for s in SHAPES}
    for w in words:
        start, end = w.start, max(w.end, w.start + MIN_SHAPE_SECONDS)
        shapes = word_shapes(w.word)
        # fold shapes so each lasts at least MIN_SHAPE_SECONDS
        max_segments = max(1, int((end - start) / MIN_SHAPE_SECONDS))
        if len(shapes) > max_segments:
            step = len(shapes) / max_segments
            shapes = [shapes[int(i * step)] for i in range(max_segments)]
        seg = (end - start) / len(shapes)
        for i, shape in enumerate(shapes):
            if shape in timeline:
                a, b = start + i * seg, start + (i + 1) * seg
                spans = timeline[shape]
                if spans and abs(spans[-1][1] - a) < 1e-6:   # merge touching spans
                    spans[-1] = (spans[-1][0], b)
                else:
                    spans.append((a, b))
    return timeline


def enable_expression(spans: List[Tuple[float, float]]) -> str:
    """FFmpeg `enable` expression that is true inside any of the spans."""
    return "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in spans) or "0"


# ---------------------------------------------------------------------------
# Audio-driven timeline: openness follows the voice, letters pick the shape
# ---------------------------------------------------------------------------

FRAME_SECONDS = 1 / 30           # one decision per video frame
OPEN_THRESHOLD = 0.16            # fraction of the line's loud-speech level: below = closed
WIDE_THRESHOLD = 0.62            # above = wide open


# A lip closure (m/b/p) is a quick touch, not a held pose: it gets this share of a vowel's time.
CLOSED_WEIGHT = 0.35


def _letter_shape_at(words, t: float) -> str:
    """The letter-based shape planned for time t, else 'closed'. Each shape of the word gets
    a share of its time; lip closures get a short one."""
    for w in words:
        if w.start <= t < max(w.end, w.start + MIN_SHAPE_SECONDS):
            shapes = word_shapes(w.word)
            weights = [CLOSED_WEIGHT if shape == "closed" else 1.0 for shape in shapes]
            position = (t - w.start) / max(w.end - w.start, 1e-3) * sum(weights)
            for shape, weight in zip(shapes, weights):
                if position < weight:
                    return shape
                position -= weight
            return shapes[-1]
    return "closed"


def mouth_timeline_from_audio(words, audio, sr: int) -> Dict[str, List[Tuple[float, float]]]:
    """Per-frame mouth shapes from the voice's loudness (audio is the full reel track,
    word times are absolute). Lips close in silences and on m/b/p; open shapes scale
    with loudness; o/u/w sounds round the lips."""
    if not words:
        return {shape: [] for shape in SHAPES}
    start = words[0].start
    loudness = _frame_loudness(audio, sr, start, max(w.end for w in words))
    if loudness is None:   # too short, or a silent preview track: letters only
        return mouth_timeline(words)
    frames = [_frame_shape(words, start + k * FRAME_SECONDS, level) for k, level in enumerate(loudness)]
    return _shape_runs(_without_blips(frames), start)


def _frame_loudness(audio, sr: int, start: float, end: float):
    """Each frame's loudness relative to the line's loud parts; None if there is nothing to measure."""
    import numpy as np

    hop = max(1, int(sr * FRAME_SECONDS))
    segment = np.asarray(audio[int(start * sr):min(len(audio), int(end * sr))], dtype=np.float32)
    if segment.size < hop:
        return None
    n = segment.size // hop
    rms = np.sqrt(np.mean(segment[:n * hop].reshape(n, hop) ** 2, axis=1))
    loud = float(np.percentile(rms, 90))
    if loud < 1e-6:
        return None
    return rms / loud


def _frame_shape(words, t: float, level: float) -> str:
    planned = _letter_shape_at(words, t + FRAME_SECONDS / 2)
    if level < OPEN_THRESHOLD or planned == "closed":
        return "closed"
    if planned in ("round", "teeth"):
        return planned
    if level >= WIDE_THRESHOLD:
        return "wide"
    return "smile" if planned == "smile" else "small"


def _without_blips(frames: List[str]) -> List[str]:
    """Fold single-frame blips into the previous shape so the mouth doesn't flicker."""
    frames = list(frames)
    for k in range(1, len(frames) - 1):
        if frames[k] != frames[k - 1] and frames[k] != frames[k + 1]:
            frames[k] = frames[k - 1]
    return frames


def _shape_runs(frames: List[str], start: float) -> Dict[str, List[Tuple[float, float]]]:
    """Consecutive frames of one shape -> (start, end) spans per open shape."""
    timeline: Dict[str, List[Tuple[float, float]]] = {shape: [] for shape in SHAPES}
    run_shape, run_start = None, start
    for k, shape in enumerate(frames + [None]):
        if shape != run_shape:
            if run_shape in timeline:
                timeline[run_shape].append((run_start, start + k * FRAME_SECONDS))
            run_shape, run_start = shape, start + k * FRAME_SECONDS
    return timeline
