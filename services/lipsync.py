"""
Viseme lip-sync from word timings (no extra model needed).

Each spoken word is turned into a sequence of mouth shapes from its letters,
spread across the word's actual duration:

    closed  m b p      (lips together) — also every pause between words
    round   o u w q    ("oo", "oh")
    wide    a          ("ah")
    small   everything else (e, i, most consonants)

Consecutive identical shapes merge, and very short segments are folded into
their neighbour so the mouth never flickers faster than MIN_SHAPE_SECONDS.
The renderer overlays one sprite per shape during its time windows.

With the voice track available, mouth_timeline_from_audio makes openness
follow the actual loudness frame by frame (quiet = closed, loud = wide) and
uses the letters only to choose round vs open and to close on m/b/p.
"""

import re
from typing import Dict, List, Tuple

SHAPES = ("small", "wide", "round")      # "closed" is the base sprite (no overlay)
MIN_SHAPE_SECONDS = 0.06

_LETTER_SHAPE = {**{c: "closed" for c in "mbp"}, **{c: "round" for c in "ouwq"}, "a": "wide"}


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
OPEN_THRESHOLD = 0.22            # fraction of the line's loud-speech level: below = closed
WIDE_THRESHOLD = 0.62            # above = wide open


def _letter_shape_at(words, t: float) -> str:
    """The letter-based shape (closed/small/wide/round) planned for time t, else 'closed'."""
    for w in words:
        if w.start <= t < max(w.end, w.start + MIN_SHAPE_SECONDS):
            shapes = word_shapes(w.word)
            k = int((t - w.start) / max(w.end - w.start, 1e-3) * len(shapes))
            return shapes[min(k, len(shapes) - 1)]
    return "closed"


def mouth_timeline_from_audio(words, audio, sr: int) -> Dict[str, List[Tuple[float, float]]]:
    """Per-frame mouth shapes from the voice's loudness (audio is the full reel track,
    word times are absolute). Lips close in silences and on m/b/p; open shapes scale
    with loudness; o/u/w sounds round the lips."""
    import numpy as np

    timeline: Dict[str, List[Tuple[float, float]]] = {s: [] for s in SHAPES}
    if not words:
        return timeline
    start, end = words[0].start, max(w.end for w in words)
    hop = max(1, int(sr * FRAME_SECONDS))
    a, b = int(start * sr), min(len(audio), int(end * sr))
    seg = np.asarray(audio[a:b], dtype=np.float32)
    if seg.size < hop:
        return mouth_timeline(words)
    n = seg.size // hop
    rms = np.sqrt(np.mean(seg[: n * hop].reshape(n, hop) ** 2, axis=1))
    loud = float(np.percentile(rms, 90))
    if loud < 1e-6:                      # silent track (preview): fall back to letters only
        return mouth_timeline(words)
    level = rms / loud

    previous, run_start = None, start
    frames = []
    for k in range(n):
        t = start + k * FRAME_SECONDS
        planned = _letter_shape_at(words, t + FRAME_SECONDS / 2)
        if level[k] < OPEN_THRESHOLD or planned == "closed":
            shape = "closed"
        elif planned == "round":
            shape = "round"
        else:
            shape = "wide" if level[k] >= WIDE_THRESHOLD else "small"
        frames.append(shape)

    # Fold single-frame blips into the previous shape so the mouth doesn't flicker.
    for k in range(1, len(frames) - 1):
        if frames[k] != frames[k - 1] and frames[k] != frames[k + 1]:
            frames[k] = frames[k - 1]

    for k, shape in enumerate(frames + [None]):
        if shape != previous:
            if previous in timeline:
                timeline[previous].append((run_start, start + k * FRAME_SECONDS))
            previous, run_start = shape, start + k * FRAME_SECONDS
    return timeline
