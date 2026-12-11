"""
The talking mouth of a picture character: drawn from how open and how wide the lips are, so it
moves smoothly instead of switching between a few fixed shapes.
"""

from typing import List, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from services.lipsync import Lips

Point = Tuple[float, float]
RGB = Tuple[int, int, int]

SMOOTHING = 4                   # drawn this many times larger, then scaled down
POINTS = 25                     # along each lip
INSIDE, TEETH, TONGUE, LIP_LINE = (84, 28, 32), (244, 240, 232), (186, 88, 88), (44, 26, 28)
LINE_PX = 2.4

# Sizes as a share of the mouth's width at rest.
NARROWEST, WIDEST = 0.52, 1.08
MAX_OPENING = 0.56
UPPER_LIP_SHARE = 0.22          # of the opening is above the resting line; the rest is the jaw dropping
SMILE_LIFT = 0.12
ROUNDNESS = 0.6                 # 1 opens to a point, 0.5 to an oval
SPARE_ROOM = 2.2                # the picture's side, in mouth widths
BARELY_OPEN_PX = 2.0


def mouth_drawing(width: float, lips: Lips, smile: float, skin: RGB) -> Image.Image:
    """The mouth in the middle of a transparent square. smile: -1 frown .. 1 grin."""
    side = round(width * SPARE_ROOM)
    half_width = width * (NARROWEST + (WIDEST - NARROWEST) * lips.stretch) / 2
    opening = width * MAX_OPENING * lips.open
    across = np.linspace(-1, 1, POINTS)
    bulge = (1 - across ** 2) ** ROUNDNESS
    resting_line = smile * SMILE_LIFT * width * (0.5 - across ** 2)
    x = side / 2 + across * half_width
    upper = list(zip(x, side / 2 + resting_line - opening * UPPER_LIP_SHARE * bulge))
    lower = list(zip(x, side / 2 + resting_line + opening * (1 - UPPER_LIP_SHARE) * bulge))

    large = Image.new("RGBA", (side * SMOOTHING, side * SMOOTHING), (0, 0, 0, 0))
    if opening > BARELY_OPEN_PX:
        _fill_mouth(large, upper, lower, opening)
        _stroke(large, lower, LIP_LINE)
    _stroke(large, upper, LIP_LINE)
    _shade_under_lip(large, lower, width, skin)
    return large.resize((side, side), Image.LANCZOS)


def _fill_mouth(large: Image.Image, upper: List[Point], lower: List[Point], opening: float) -> None:
    """The dark inside, the upper teeth along the top and the tongue along the bottom."""
    inside = _area(large.size, [*upper, *reversed(lower)])
    large.paste(INSIDE, mask=inside)
    tongue_top = [(x, y - opening * 0.26) for x, y in lower]
    large.paste(TONGUE, mask=ImageChops.multiply(inside, _area(large.size, _middle([*tongue_top], 0.75), lower)))
    teeth_bottom = [(x, y + opening * 0.26) for x, y in upper]
    large.paste(TEETH, mask=ImageChops.multiply(inside, _area(large.size, _middle(teeth_bottom, 0.85), upper)))


def _middle(curve: List[Point], share: float) -> List[Point]:
    """The middle part of a curve."""
    skipped = round(len(curve) * (1 - share) / 2)
    return curve[skipped:len(curve) - skipped]


def _area(size: Tuple[int, int], curve: List[Point], other_side: List[Point] = ()) -> Image.Image:
    """A mask of what lies between two curves (or inside one closed curve)."""
    if other_side:
        left, right = curve[0][0], curve[-1][0]
        curve = [*curve, *reversed([point for point in other_side if left <= point[0] <= right])]
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(_enlarged(curve), fill=255)
    return mask


def _stroke(large: Image.Image, curve: List[Point], color: RGB, width: float = LINE_PX) -> None:
    pen = ImageDraw.Draw(large)
    points = _enlarged(curve)
    pen.line(points, fill=color, width=round(width * SMOOTHING), joint="curve")
    radius = width * SMOOTHING / 2
    for x, y in (points[0], points[-1]):
        pen.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color)


def _shade_under_lip(large: Image.Image, lower: List[Point], width: float, skin: RGB) -> None:
    """The small shadow below the lower lip, which moves with the jaw."""
    below = [(x, y + width * 0.17) for x, y in _middle(lower, 0.45)]
    _stroke(large, below, tuple(int(channel * 0.86) for channel in skin), width=2.0)


def _enlarged(points: List[Point]) -> List[Point]:
    return [(x * SMOOTHING, y * SMOOTHING) for x, y in points]
