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
