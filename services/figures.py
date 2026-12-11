"""
Characters that are not people: the Stone Head and the seagull.

The Stone Head is the moai emoji from Google's Noto Emoji (assets/emoji), with a mouth that
opens. The seagull is our own drawing in the same style. Both are drawn from a FigurePose on the CANVAS_W x CANVAS_H canvas the human rig uses. draw_figure()
gives the picture at PAINT_SCALE times that size, so it stays sharp when shown large.
"""

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from config.avatars import avatar_of
from services.avatars import draw_avatar
from services.character_rig import CANVAS_H, CANVAS_W, EXPRESSIONS, Expression, Pose, _smooth_loop, render_pose

Point = Tuple[float, float]
RGB = Tuple[int, int, int]
PAINT_SCALE = 2


@dataclass(frozen=True)
class FigurePose:
    emotion: str = "neutral"
    mouth: str = "closed"               # a lip-sync shape
    blinking: bool = False
    wings: str = "down"                 # "down", "out" or "up"
    faces_right: bool = False

    @property
    def expression(self) -> Expression:
        return EXPRESSIONS.get(self.emotion, EXPRESSIONS["neutral"])


# ---------------------------------------------------------------------------
# Painting
# ---------------------------------------------------------------------------

class _Painter:
    """Flat painting in canvas coordinates. Shapes are masks that get filled."""

    def __init__(self):
        self.image = Image.new("RGBA", (CANVAS_W * PAINT_SCALE, CANVAS_H * PAINT_SCALE), (0, 0, 0, 0))

    def shape(self, points: List[Point]) -> Image.Image:
        return self._mask(lambda pen, outline: pen.polygon(outline, fill=255), _smooth_loop(points))

    def ellipse(self, center: Point, rx: float, ry: float) -> Image.Image:
        x, y = center
        return self._mask(lambda pen, box: pen.ellipse(box, fill=255), [(x - rx, y - ry), (x + rx, y + ry)])

    def line(self, points: List[Point], width: float) -> Image.Image:
        def draw(pen, path):
            pen.line(path, fill=255, width=round(width * PAINT_SCALE), joint="curve")
            radius = width * PAINT_SCALE / 2
            for x, y in path:
                pen.ellipse([x - radius, y - radius, x + radius, y + radius], fill=255)
        return self._mask(draw, points)

    def rim(self, points: List[Point], width: float, color: RGB) -> None:
        """A border around a shape, to be painted before the shape itself."""
        loop = _smooth_loop(points)
        self.fill(self.line([*loop, loop[0]], width * 2), color)

    def _mask(self, draw, points: List[Point]) -> Image.Image:
        mask = Image.new("L", self.image.size, 0)
        draw(ImageDraw.Draw(mask), [(x * PAINT_SCALE, y * PAINT_SCALE) for x, y in points])
        return mask

    def fill(self, mask: Image.Image, color: RGB, inside: Image.Image = None) -> Image.Image:
        if inside is not None:
            mask = ImageChops.multiply(mask, inside)
        layer = Image.new("RGBA", self.image.size, color + (0,))
        layer.putalpha(mask)
        self.image.alpha_composite(layer)
        return mask

    def shade(self, mask: Image.Image, color: RGB, shift: Point) -> None:
        """A hard-edged band of shadow along the far side of a shape."""
        lit = ImageChops.offset(mask, round(shift[0] * PAINT_SCALE), round(shift[1] * PAINT_SCALE))
        self.fill(ImageChops.subtract(mask, lit), color)


# ---------------------------------------------------------------------------
# Stone Head: the emoji itself, exactly as it is, except that its mouth opens
# ---------------------------------------------------------------------------

MOAI_PICTURE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "emoji", "moai.png")
STONE_HEAD_TOP = (275, 26)      # where a bird can sit
STONE_MOUTH_Y = 500             # the middle of its mouth
# Pixels of the 1440 x 1440 picture: the underside of the upper lip, and the bottom of the chin.
LIP_X, LIP_Y = (306, 376, 464, 560, 680), (996, 968, 964, 976, 1004)
CHIN_Y = 1330
MOUTH_INSIDE = (46, 38, 38)
STONE_JAW_DROP = {"closed": 0, "small": 24, "wide": 78, "round": 56, "smile": 40, "teeth": 16}


def _paint_stone(pose: FigurePose) -> Image.Image:
    picture = _moai_with_mouth_open(STONE_JAW_DROP[pose.mouth])
    canvas = Image.new("RGBA", (CANVAS_W * PAINT_SCALE, CANVAS_H * PAINT_SCALE), (0, 0, 0, 0))
    margin = (picture.width - canvas.width) // 2
    canvas.alpha_composite(picture.crop((margin, 0, margin + canvas.width, canvas.height)))
    return canvas


@lru_cache(maxsize=None)        # one picture per mouth shape
def _moai_with_mouth_open(drop: int) -> Image.Image:
    """The lips part by up to `drop` pixels; the lower lip and chin squeeze down to make room, so
    the outline of the head never changes."""
    picture = np.array(Image.open(MOAI_PICTURE).convert("RGBA"))
    opened = picture.copy()
    middle, half_width = (LIP_X[0] + LIP_X[-1]) / 2, (LIP_X[-1] - LIP_X[0]) / 2
    for x in range(LIP_X[0], LIP_X[-1] + 1):
        gap = round(drop * (1 - ((x - middle) / half_width) ** 2) ** 0.5)
        if gap == 0:
            continue
        lip = round(float(np.interp(x, LIP_X, LIP_Y)))
        squeezed = np.linspace(lip, CHIN_Y, CHIN_Y - lip - gap, endpoint=False).astype(int)
        opened[lip:lip + gap, x, :3] = MOUTH_INSIDE
        opened[lip + gap:CHIN_Y, x] = picture[squeezed, x]
    return Image.fromarray(opened)


# ---------------------------------------------------------------------------
# Seagull: drawn to the emoji set's recipe, side-on and facing left
# ---------------------------------------------------------------------------

GULL_FEET_Y = 706
INK, WHITE = (42, 45, 47), (255, 255, 255)
PLUMAGE, PLUMAGE_SHADE, RIM = (240, 246, 247), (212, 219, 223), (176, 180, 183)
WING, WING_FAR, WING_SHINE, WING_TIP = (158, 167, 176), (126, 135, 144), (190, 198, 205), (66, 66, 66)
BEAK, BEAK_SHADE, BEAK_SPOT = (253, 190, 40), (245, 150, 30), (229, 57, 53)
THROAT, TONGUE, LEG = (110, 28, 36), (240, 98, 108), (249, 125, 35)
BEAK_GAPE = {"closed": 0, "small": 22, "wide": 70, "round": 50, "smile": 38, "teeth": 14}
EYE = (176, 318)

_GULL_BODY = [(200, 226), (266, 244), (304, 304), (318, 372), (372, 424), (452, 470), (546, 506), (490, 574),
              (410, 640), (300, 670), (194, 646), (134, 570), (116, 480), (122, 410), (104, 356), (110, 288), (146, 242)]
# The near wing in each position, where its dark tip is, and its shine; "up" also shows the far wing.
_WINGS = {
    "down": ([(246, 448), (320, 424), (410, 462), (540, 548), (440, 572), (336, 580), (264, 530)], (532, 548), (320, 462)),
    "out": ([(262, 470), (350, 400), (450, 360), (552, 344), (520, 430), (430, 510), (330, 548), (268, 530)], (552, 350), (368, 432)),
    "up": ([(262, 490), (290, 380), (360, 270), (470, 160), (506, 190), (476, 320), (410, 450), (320, 546)], (492, 168), (354, 360)),
}
_FAR_WING = [(240, 430), (262, 310), (318, 196), (366, 130), (392, 190), (372, 310), (330, 420)]


def _paint_gull(pose: FigurePose) -> Image.Image:
    paint = _Painter()
    if pose.wings == "up":
        paint.fill(paint.shape(_FAR_WING), WING_FAR)
    for x in (244, 312):
        paint.fill(paint.line([(x, 650), (x, 696)], 17), LEG)
        paint.fill(paint.shape([(x - 48, 712), (x - 14, 692), (x + 14, 696), (x + 12, 713)]), LEG)
    paint.rim(_GULL_BODY, 8, RIM)
    body = paint.fill(paint.shape(_GULL_BODY), PLUMAGE)
    paint.shade(body, PLUMAGE_SHADE, (-16, -26))
    paint.fill(paint.ellipse((236, 272), 24, 11), WHITE, inside=body)
    paint.fill(paint.ellipse((160, 500), 11, 30), WHITE, inside=body)
    _paint_gull_wing(paint, pose.wings)
    _paint_gull_eye(paint, pose)
    _paint_beak(paint, BEAK_GAPE[pose.mouth])
    return paint.image.transpose(Image.FLIP_LEFT_RIGHT) if pose.faces_right else paint.image


def _paint_gull_wing(paint: _Painter, position: str) -> None:
    points, tip, shine = _WINGS[position]
    wing = paint.fill(paint.shape(points), WING)
    paint.shade(wing, WING_FAR, (-4, -14))
    paint.fill(paint.ellipse(tip, 62, 50), WING_TIP, inside=wing)
    paint.fill(paint.ellipse(shine, 34, 10), WING_SHINE, inside=wing)


def _paint_gull_eye(paint: _Painter, pose: FigurePose) -> None:
    """The set's plain black dot, which pops wide open when the gull is alarmed."""
    x, y = EYE
    if pose.blinking:
        paint.fill(paint.line([(x - 20, y), (x, y + 8), (x + 20, y)], 8), INK)
        return
    if pose.expression.eye_open > 1:
        paint.fill(paint.ellipse(EYE, 48, 52), RIM)
        paint.fill(paint.ellipse(EYE, 41, 45), WHITE)
    paint.fill(paint.ellipse((x - 3, y), 17, 19), INK)
    paint.fill(paint.ellipse((x - 9, y - 8), 5, 5), WHITE)
    if pose.expression.brow_tilt < 0:
        paint.fill(paint.line([(x - 34, y - 22), (x + 24, y - 40)], 11), INK)


def _paint_beak(paint: _Painter, gape: float) -> None:
    if gape:
        paint.fill(paint.shape([(122, 350), (62, 366), (66, 376 + gape), (118, 388 + gape * 0.5)]), THROAT)
        paint.fill(paint.ellipse((98, 374 + gape * 0.6), 17, 5 + gape * 0.1), TONGUE)
    lower = paint.fill(paint.shape([(126, 372 + gape * 0.35), (70, 372 + gape), (52, 380 + gape), (74, 398 + gape), (124, 404 + gape * 0.5)]), BEAK_SHADE)
    paint.fill(paint.ellipse((78, 386 + gape), 9, 9), BEAK_SPOT, inside=lower)
    upper = paint.fill(paint.shape([(128, 326), (70, 332), (26, 358), (28, 388), (46, 378), (126, 382)]), BEAK)
    paint.shade(upper, BEAK_SHADE, (0, -13))


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

FIGURES: Dict[str, Callable[[FigurePose], Image.Image]] = {"stone": _paint_stone, "gull": _paint_gull}
WINGS_FOR_GESTURE = {"raise": "up", "explain": "out", "point": "out", "shrug": "out"}


@lru_cache(maxsize=24)          # about 6 MB each
def draw_figure(key: str, pose: FigurePose) -> Image.Image:
    """The figure in `pose`, PAINT_SCALE times the canvas size."""
    return FIGURES[key](pose)


def figure_pose(pose: Pose) -> FigurePose:
    """The animator's pose as a figure can play it."""
    return FigurePose(pose.emotion, pose.mouth, pose.blinking, WINGS_FOR_GESTURE.get(pose.gesture, "down"))


def draw_character(key: str, pose: Pose, mirrored: bool = False) -> Image.Image:
    """Any character in `pose` at canvas size: their picture, a figure, or a person drawn by the rig."""
    if avatar_of(key):
        return draw_avatar(key, pose, mirrored)
    if key not in FIGURES:
        return render_pose(key, replace(pose, smooth_lips=None), mirrored)
    image = draw_figure(key, figure_pose(pose)).resize((CANVAS_W, CANVAS_H), Image.LANCZOS)
    return image.transpose(Image.FLIP_LEFT_RIGHT) if mirrored else image
