"""
Cartoon character rig: draws a character's bust in any pose.

A pose is an emotion (brows, eyes, smile, blush), a mouth shape (from lip-sync),
open or blinking eyes, and an arm gesture. Everything is drawn from the
character's Look in config/characters.py, so a new character needs no artwork.

Drawing happens at SUPERSAMPLE times the final size and is scaled down, which
gives smooth anti-aliased outlines. Each distinct pose is drawn once and cached.

Coordinates below are in final canvas pixels (CANVAS_W x CANVAS_H) and are
multiplied by SUPERSAMPLE only inside the drawing helpers.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter

from config.characters import Look, character
from services.lipsync import LIPS_FOR_SHAPE, Lips

CANVAS_W, CANVAS_H = 560, 720
SUPERSAMPLE = 2
OUTLINE = (28, 24, 30)
OUTLINE_PX = 4

MOUTH_SHAPES = ("closed", "small", "wide", "round", "smile", "teeth")
GESTURES = ("rest", "explain", "point", "raise", "shrug", "cross")

HEAD_CENTER = (280, 326)
HEAD_RX, HEAD_RY = 118, 142
EYE_DX, EYE_Y = 46, -12          # eye centres relative to the head centre
MOUTH_Y = 78
SHOULDER_Y = 520
LEFT_SHOULDER, RIGHT_SHOULDER = (150, 540), (410, 540)
ARM_PX = 50
HAND_R = 26


@dataclass(frozen=True)
class Expression:
    brow_lift: float = 0.0        # px up
    brow_tilt: float = 0.0        # px the inner ends rise (+ worried) or drop (- angry)
    brow_asymmetry: float = 0.0   # px the right brow rises above the left (skeptical)
    eye_open: float = 1.0         # eye height factor
    pupil: float = 1.0            # iris size factor
    smile: float = 0.0            # -1 frown .. 1 grin
    blush: bool = False
    sweat: bool = False


EXPRESSIONS = {
    "neutral":   Expression(smile=0.15),
    "excited":   Expression(brow_lift=10, eye_open=1.15, smile=0.9, blush=True),
    "shocked":   Expression(brow_lift=18, brow_tilt=4, eye_open=1.35, pupil=0.7, smile=-0.2),
    "confused":  Expression(brow_tilt=6, brow_asymmetry=12, smile=-0.25),
    "annoyed":   Expression(brow_lift=-4, brow_tilt=-10, eye_open=0.75, smile=-0.55),
    "sarcastic": Expression(brow_asymmetry=10, eye_open=0.7, smile=0.35),
    "proud":     Expression(brow_lift=4, eye_open=0.85, smile=0.7, blush=True),
    "nervous":   Expression(brow_lift=6, brow_tilt=9, eye_open=1.05, pupil=0.8, smile=-0.3, sweat=True),
    "deadpan":   Expression(brow_lift=-2, eye_open=0.6, smile=0.0),
}

NECK_PIVOT = (280, 462)          # the head tilts about this point


@dataclass(frozen=True)
class Pose:
    emotion: str = "neutral"
    mouth: str = "closed"
    blinking: bool = False
    gesture: str = "rest"
    head_tilt: float = 0.0       # degrees, + leans the head toward the partner
    head_drop: float = 0.0       # px the head dips (a nod on a stressed syllable)
    gaze: float = 1.0            # 1 looks at the partner, 0 at the camera
    brow_raise: float = 0.0      # extra px of eyebrow lift for emphasis
    smooth_lips: Optional[Lips] = None     # the mouth between two shapes, for characters that can show it

    @property
    def lips(self) -> Lips:
        return self.smooth_lips or LIPS_FOR_SHAPE[self.mouth]


def render_pose(character_key: str, pose: Pose, mirrored: bool = False) -> Image.Image:
    """The character in `pose` as an RGBA CANVAS_W x CANVAS_H image (cached).

    The drawing is three layers: the body, the head (tilted and dipped as a unit about
    the neck) and the arms in front, so gestures can reach up past the face."""
    return _render_cached(character_key, pose, mirrored)


@lru_cache(maxsize=128)   # ~1.6 MB per image: keep the caches bounded
def _render_cached(character_key: str, pose: Pose, mirrored: bool) -> Image.Image:
    look = character(character_key).look
    image = _body_layer(look).copy()
    image.alpha_composite(_posed_head(character_key, pose))
    image.alpha_composite(_arms_layer(character_key, pose.gesture))
    image = as_sticker(image)
    return image.transpose(Image.FLIP_LEFT_RIGHT) if mirrored else image


STICKER_BORDER_PX = 7          # white cut-out border, so the character pops off busy gameplay
SHADOW_BLUR_PX = 10
SHADOW_OPACITY = 0.45


def as_sticker(image: Image.Image) -> Image.Image:
    """The drawing on a white cut-out border with a soft dark shadow behind it."""
    alpha = image.getchannel("A")
    border = alpha.filter(ImageFilter.MaxFilter(STICKER_BORDER_PX * 2 + 1))
    shadow = border.filter(ImageFilter.GaussianBlur(SHADOW_BLUR_PX)).point(lambda a: int(a * SHADOW_OPACITY))

    sticker = Image.new("RGBA", image.size, (0, 0, 0, 0))
    sticker.putalpha(shadow)
    white = Image.new("RGBA", image.size, (255, 255, 255, 0))
    white.putalpha(border)
    sticker.alpha_composite(white)
    sticker.alpha_composite(image)
    return sticker


@lru_cache(maxsize=16)
def _body_layer(look: Look) -> Image.Image:
    def draw(pen: _Pen) -> None:
        _draw_torso(pen, look)
        _draw_neck(pen, look)
    return _drawn(draw)


@lru_cache(maxsize=64)
def _arms_layer(character_key: str, gesture: str) -> Image.Image:
    look = character(character_key).look

    def draw(pen: _Pen) -> None:
        _draw_gesture(pen, look, gesture)
    return _drawn(draw)


def _posed_head(character_key: str, pose: Pose) -> Image.Image:
    face = Face(pose.emotion, pose.mouth, pose.blinking, pose.gaze, pose.brow_raise)
    head = _head_layer(character_key, face)
    if not pose.head_tilt and not pose.head_drop:
        return head
    pivot_x, pivot_y = NECK_PIVOT
    return head.rotate(-pose.head_tilt, resample=Image.BICUBIC, center=(pivot_x, pivot_y),
                       translate=(0, pose.head_drop))


@dataclass(frozen=True)
class Face:
    emotion: str
    mouth: str
    blinking: bool
    gaze: float
    brow_raise: float


@lru_cache(maxsize=384)
def _head_layer(character_key: str, face: Face) -> Image.Image:
    look = character(character_key).look
    expression = EXPRESSIONS.get(face.emotion, EXPRESSIONS["neutral"])

    def draw(pen: _Pen) -> None:
        if look.hair_style == "long":
            _draw_hair_behind(pen, look)
        _draw_ears(pen, look)
        _draw_head(pen, look)
        _draw_hair(pen, look)
        _draw_eyes(pen, look, expression, face.blinking, face.gaze)
        _draw_brows(pen, look, expression, face.brow_raise)
        _draw_nose(pen, look)
        if look.mustache:
            _draw_mustache(pen, look)
        _draw_mouth(pen, expression, face.mouth)
        if expression.blush:
            _draw_blush(pen, look)
        if look.glasses:
            _draw_glasses(pen)
        if expression.sweat:
            _draw_sweat(pen)
    return _drawn(draw)


def _drawn(draw) -> Image.Image:
    """Run `draw` on a transparent supersampled canvas and return it at final size."""
    canvas = Image.new("RGBA", (CANVAS_W * SUPERSAMPLE, CANVAS_H * SUPERSAMPLE), (0, 0, 0, 0))
    draw(_Pen(ImageDraw.Draw(canvas)))
    return canvas.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Drawing primitives in canvas coordinates
# ---------------------------------------------------------------------------

class _Pen:
    """ImageDraw wrapper that takes final-canvas coordinates and draws supersampled."""

    def __init__(self, draw: ImageDraw.ImageDraw):
        self.draw = draw

    @staticmethod
    def _scale(points) -> List[float]:
        return [value * SUPERSAMPLE for value in points]

    def ellipse(self, center: Tuple[float, float], rx: float, ry: float, fill, outline: bool = True) -> None:
        x, y = center
        self.draw.ellipse(self._scale((x - rx, y - ry, x + rx, y + ry)), fill=fill,
                          outline=OUTLINE if outline else None, width=OUTLINE_PX * SUPERSAMPLE)

    def polygon(self, points: List[Tuple[float, float]], fill, outline: bool = True) -> None:
        flat = self._scale([value for point in points for value in point])
        self.draw.polygon(flat, fill=fill)
        if outline:
            self.draw.line(flat + flat[:2], fill=OUTLINE, width=OUTLINE_PX * SUPERSAMPLE, joint="curve")

    def blob(self, points: List[Tuple[float, float]], fill, outline: bool = True) -> None:
        """A closed smooth shape through `points`."""
        self.polygon(_smooth_loop(points), fill, outline)

    def line(self, points: List[Tuple[float, float]], width: float, fill=OUTLINE) -> None:
        flat = self._scale([value for point in points for value in point])
        self.draw.line(flat, fill=fill, width=int(width * SUPERSAMPLE), joint="curve")

    def arc(self, center: Tuple[float, float], rx: float, ry: float, start: float, end: float, width: float) -> None:
        x, y = center
        self.draw.arc(self._scale((x - rx, y - ry, x + rx, y + ry)), start, end,
                      fill=OUTLINE, width=int(width * SUPERSAMPLE))

    def chord(self, center: Tuple[float, float], rx: float, ry: float, start: float, end: float, fill,
              outline: bool = True) -> None:
        x, y = center
        self.draw.chord(self._scale((x - rx, y - ry, x + rx, y + ry)), start, end, fill=fill,
                        outline=OUTLINE if outline else None, width=OUTLINE_PX * SUPERSAMPLE)

    def rounded_box(self, box: Tuple[float, float, float, float], radius: float, fill, outline: bool = True) -> None:
        self.draw.rounded_rectangle(self._scale(box), radius=radius * SUPERSAMPLE, fill=fill,
                                    outline=OUTLINE if outline else None, width=OUTLINE_PX * SUPERSAMPLE)


SMOOTH_STEPS = 10              # curve points drawn between two control points


def _smooth_loop(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """A closed Catmull-Rom curve through `points`."""
    curve = []
    count = len(points)
    for i in range(count):
        before, start, end, after = (points[(i + k) % count] for k in (-1, 0, 1, 2))
        for step in range(SMOOTH_STEPS):
            t = step / SMOOTH_STEPS
            curve.append(tuple(_catmull_rom(*axis, t) for axis in zip(before, start, end, after)))
    return curve


def _catmull_rom(a: float, b: float, c: float, d: float, t: float) -> float:
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)


def _head_size(look: Look) -> Tuple[float, float]:
    return HEAD_RX * look.head_width, HEAD_RY * look.head_height


def _darker(color, amount: float = 0.82):
    return tuple(int(channel * amount) for channel in color[:3])


def _mix(color, other, amount: float):
    """`amount` of the way from color to other (a solid colour, so nothing shows through)."""
    return tuple(int(a + (b - a) * amount) for a, b in zip(color[:3], other[:3]))


# ---------------------------------------------------------------------------
# Body
# ---------------------------------------------------------------------------

TORSO = _smooth_loop([(62, CANVAS_H + 60), (84, 610), (116, 534), (190, 504), (280, 498), (370, 504),
                      (444, 534), (476, 610), (498, CANVAS_H + 60)])
SLEEVE_SEAMS = ([(142, 606), (150, 660), (152, CANVAS_H)], [(418, 606), (410, 660), (408, CANVAS_H)])


def _draw_torso(pen: _Pen, look: Look) -> None:
    if look.jacket:
        OUTFITS[look.outfit](pen, look)
    else:
        _draw_shirt_sleeves(pen, look)
    for seam in SLEEVE_SEAMS:
        pen.line(seam, width=4, fill=_darker(look.sleeve, 0.6))
    if look.tie:
        _draw_tie(pen, look.tie)


def _draw_suit(pen: _Pen, look: Look) -> None:
    pen.polygon(TORSO, look.jacket)
    pen.polygon([(232, 500), (328, 500), (280, 640)], look.shirt)
    lapel_left = [(232, 500), (200, 520), (262, 650), (280, 640)]
    lapel_right = [(328, 500), (360, 520), (298, 650), (280, 640)]
    pen.polygon(lapel_left, _darker(look.jacket, 0.88))
    pen.polygon(lapel_right, _darker(look.jacket, 0.88))


def _draw_hoodie(pen: _Pen, look: Look) -> None:
    """A hoodie: the hood bunched behind the neck, a T-shirt collar, drawstrings and a pocket."""
    pen.ellipse((280, 500), 128, 46, _darker(look.jacket, 0.82))
    pen.polygon(TORSO, look.jacket)
    pen.chord((280, 500), 62, 44, 0, 180, look.shirt)
    for side in (-1, 1):
        x = 280 + side * 34
        pen.line([(x, 536), (x - side * 4, 606)], width=7, fill=_darker(look.shirt, 0.95))
        pen.ellipse((x - side * 4, 612), 7, 7, look.shirt)
    pen.polygon([(206, 640), (354, 640), (388, CANVAS_H + 10), (172, CANVAS_H + 10)], _darker(look.jacket, 0.9))


def _draw_cardigan(pen: _Pen, look: Look) -> None:
    """A knitted cardigan: a deep V over the shirt, a ribbed edge and wooden buttons."""
    pen.polygon(TORSO, look.jacket)
    pen.polygon([(214, 500), (346, 500), (280, 664)], look.shirt)
    edge = _darker(look.jacket, 0.78)
    pen.line([(214, 500), (280, 664), (280, CANVAS_H)], width=18, fill=edge)
    pen.line([(346, 500), (280, 664)], width=18, fill=edge)
    for button_y in (682, 712):
        pen.ellipse((280, button_y), 8, 8, (214, 170, 110))


OUTFITS = {"suit": _draw_suit, "hoodie": _draw_hoodie, "cardigan": _draw_cardigan}


def _draw_shirt_sleeves(pen: _Pen, look: Look) -> None:
    """A plain dress shirt: a button placket and, for some, a pocket of pens."""
    pen.polygon(TORSO, look.shirt)
    pen.line([(280, 530), (280, CANVAS_H)], width=4, fill=_darker(look.shirt, 0.8))
    for button_y in (580, 640, 700):
        pen.ellipse((280, button_y), 4, 4, _darker(look.shirt, 0.7), outline=False)
    if look.pocket_pens:
        _draw_pocket_pens(pen, look)


def _draw_pocket_pens(pen: _Pen, look: Look) -> None:
    pocket = (330, 590, 392, 652)
    pen.rounded_box(pocket, 6, _darker(look.shirt, 0.94))
    pen.line([(344, 574), (344, 600)], width=7, fill=(40, 60, 140))
    pen.line([(358, 578), (358, 600)], width=7, fill=(30, 30, 34))


def _draw_tie(pen: _Pen, tie) -> None:
    pen.polygon([(266, 502), (294, 502), (288, 522), (272, 522)], tie)
    pen.polygon([(272, 522), (288, 522), (300, 610), (280, 636), (260, 610)], tie)


def _draw_neck(pen: _Pen, look: Look) -> None:
    pen.rounded_box((244, 420, 316, 516), 16, _darker(look.skin, 0.86))
    pen.polygon([(232, 492), (280, 520), (328, 492), (322, 506), (280, 534), (238, 506)], look.shirt)


def _draw_ears(pen: _Pen, look: Look) -> None:
    rx, _ = _head_size(look)
    cx, cy = HEAD_CENTER
    for side in (-1, 1):
        pen.ellipse((cx + side * (rx - 6), cy + 8), 24, 34, look.skin)
        pen.arc((cx + side * (rx - 6), cy + 8), 12, 18, 200 if side < 0 else -20, 340 if side < 0 else 120, 3)


def _draw_head(pen: _Pen, look: Look) -> None:
    rx, ry = _head_size(look)
    pen.ellipse(HEAD_CENTER, rx, ry, look.skin)
    cx, cy = HEAD_CENTER
    pen.arc((cx, cy + ry - 30), 26, 10, 30, 150, 3)   # chin


def _draw_hair(pen: _Pen, look: Look) -> None:
    rx, ry = _head_size(look)
    cx, cy = HEAD_CENTER
    top = cy - ry
    if look.hair_style == "flat_top":
        pen.rounded_box((cx - rx + 4, top - 26, cx + rx - 4, top + 52), 18, look.hair)
        pen.polygon([(cx - rx + 2, top + 40), (cx - rx + 14, cy - 10), (cx - rx + 2, cy - 4)], look.hair)
        pen.polygon([(cx + rx - 2, top + 40), (cx + rx - 14, cy - 10), (cx + rx - 2, cy - 4)], look.hair)
    elif look.hair_style == "curly":
        _draw_curls(pen, look, cx, rx, top)
    elif look.hair_style == "center_part":
        _draw_center_part(pen, look, cx, cy, rx, top)
    elif look.hair_style == "tousled":
        _draw_tousled(pen, look, cx, cy, rx, top)
    elif look.hair_style == "neat":
        _draw_neat(pen, look, cx, cy, rx, top)
    elif look.hair_style == "long":
        _draw_long(pen, look, cx, cy, rx, top)
    elif look.hair_style == "receding":
        for side in (-1, 1):
            pen.blob([(cx + side * (rx - 20), cy - 84), (cx + side * (rx + 8), cy - 62),
                      (cx + side * (rx + 18), cy - 18), (cx + side * (rx + 4), cy + 24),
                      (cx + side * (rx - 14), cy + 8), (cx + side * (rx - 20), cy - 40)], look.hair)
    else:   # "swoop": a side part with a big fringe swept across the forehead
        pen.chord((cx, top + 70), rx + 6, 92, 180, 360, look.hair)
        pen.polygon([(cx - rx + 4, top + 66), (cx - 20, top + 24), (cx + rx - 10, top + 52),
                     (cx + rx + 4, top + 92), (cx + 40, top + 62), (cx - 40, top + 92)], look.hair)
        pen.polygon([(cx - rx + 2, top + 64), (cx - rx + 18, cy - 18), (cx - rx - 2, cy - 10)], look.hair)


def _draw_curls(pen: _Pen, look: Look, cx: float, rx: float, top: float) -> None:
    """A big mop of curls: overlapping puffs with one outline around them all."""
    puffs = [(cx + rx * x, top + y, r) for x, y, r in (
        (-0.98, 92, 30), (-0.86, 48, 38), (-0.54, 12, 44), (-0.14, -10, 48), (0.28, -8, 46),
        (0.64, 16, 42), (0.90, 52, 36), (0.98, 94, 28), (-0.40, 30, 34), (0.02, 24, 36), (0.44, 30, 34))]
    for x, y, r in puffs:
        pen.ellipse((x, y), r + OUTLINE_PX, r + OUTLINE_PX, OUTLINE, outline=False)
    for x, y, r in puffs:
        pen.ellipse((x, y), r, r, look.hair, outline=False)
    for x, y, r in puffs[2:6]:
        pen.arc((x, y + 6), r * 0.5, r * 0.5, 200, 330, 4)


def _draw_center_part(pen: _Pen, look: Look, cx: float, cy: float, rx: float, top: float) -> None:
    """Two flat curtains of hair parted in the middle, combed down over the temples."""
    pen.chord((cx, top + 64), rx + 8, 86, 180, 360, look.hair)
    for side in (-1, 1):
        curtain = [(cx + side * 4, top + 4), (cx + side * (rx * 0.55), top + 14),
                   (cx + side * (rx + 8), top + 64), (cx + side * (rx + 2), cy - 6),
                   (cx + side * (rx - 18), cy - 20), (cx + side * (rx - 30), top + 74),
                   (cx + side * 10, top + 50)]
        pen.polygon(curtain, look.hair)
    pen.line([(cx, top + 6), (cx, top + 46)], width=4, fill=_darker(look.hair, 0.7))


def _draw_tousled(pen: _Pen, look: Look, cx: float, cy: float, rx: float, top: float) -> None:
    """Floppy hair pushed to one side, with loose tufts over the forehead and ears."""
    pen.blob([(cx - rx - 8, cy - 26), (cx - rx - 10, top + 62), (cx - rx * 0.7, top + 2), (cx - rx * 0.2, top - 30),
              (cx + rx * 0.4, top - 26), (cx + rx * 0.9, top + 14), (cx + rx + 14, top + 64), (cx + rx + 8, cy - 22),
              (cx + rx - 12, cy - 40), (cx + rx - 22, top + 72), (cx + rx * 0.45, top + 46),
              (cx + rx * 0.2, top + 70), (cx - rx * 0.15, top + 44), (cx - rx * 0.4, top + 78),
              (cx - rx * 0.72, top + 66), (cx - rx + 12, cy - 44)], look.hair)
    for start, end in (((-0.5, 4), (-0.28, 42)), ((0.0, -14), (0.14, 34)), ((0.5, -6), (0.5, 34))):
        pen.line([(cx + rx * start[0], top + start[1]), (cx + rx * end[0], top + end[1])], width=4,
                 fill=_darker(look.hair, 0.7))


def _draw_neat(pen: _Pen, look: Look, cx: float, cy: float, rx: float, top: float) -> None:
    """Short, tidy hair with a straight hairline and trimmed sideburns."""
    pen.blob([(cx - rx - 2, cy - 14), (cx - rx - 6, top + 70), (cx - rx * 0.75, top + 10), (cx, top - 16),
              (cx + rx * 0.75, top + 10), (cx + rx + 6, top + 70), (cx + rx + 2, cy - 14), (cx + rx - 14, cy - 40),
              (cx + rx * 0.72, top + 56), (cx, top + 46), (cx - rx * 0.72, top + 56), (cx - rx + 14, cy - 40)],
             look.hair)


def _draw_hair_behind(pen: _Pen, look: Look) -> None:
    """The back of long hair: down to the shoulders on both sides, leaving the neck clear."""
    rx, ry = _head_size(look)
    cx, cy = HEAD_CENTER
    top, shoulders = cy - ry, cy + ry + 40
    right_half = [(cx + rx * 0.7, top + 6), (cx + rx + 22, cy - 60), (cx + rx + 26, cy + 40), (cx + rx + 40, cy + 120),
                  (cx + rx + 14, shoulders), (cx + rx - 34, shoulders - 10), (cx + rx - 42, cy + ry - 20)]
    left_half = [(2 * cx - x, y) for x, y in reversed(right_half)]
    pen.blob([*right_half, *left_half, (cx, top - 12)], look.hair)


def _draw_long(pen: _Pen, look: Look, cx: float, cy: float, rx: float, top: float) -> None:
    """The front of long hair: a side parting, swept down past the temples on both sides."""
    parting = (cx - rx * 0.3, top - 2)
    pen.blob([parting, (cx - rx * 0.75, top + 10), (cx - rx - 12, top + 76), (cx - rx - 18, cy + 30),
              (cx - rx - 4, cy + 84), (cx - rx + 8, cy + 20), (cx - rx + 22, cy - 46), (cx - rx * 0.4, top + 48)],
             look.hair)
    pen.blob([parting, (cx + rx * 0.4, top - 8), (cx + rx + 4, top + 44), (cx + rx + 18, cy - 10), (cx + rx + 6, cy + 84),
              (cx + rx - 8, cy + 20), (cx + rx - 20, cy - 44), (cx + rx * 0.45, top + 66), (cx - rx * 0.1, top + 40)],
             look.hair)


# ---------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------

def _eye_centers() -> Tuple[Tuple[float, float], Tuple[float, float]]:
    cx, cy = HEAD_CENTER
    return (cx - EYE_DX, cy + EYE_Y), (cx + EYE_DX, cy + EYE_Y)


def _draw_lashes(pen: _Pen, center: Tuple[float, float], expression: Expression) -> None:
    """Three lashes flicking out from the outer corner of the eye."""
    x, y = center
    outward = -1 if x < HEAD_CENTER[0] else 1
    top = y - 21 * expression.eye_open
    for along, length in ((10, 9), (17, 11), (22, 12)):
        root = (x + outward * along, top + along * 0.45)
        pen.line([root, (root[0] + outward * length, root[1] - length * 0.8)], width=4)


GAZE_PX = 6     # how far the pupils travel from looking at the camera to looking at the partner


def _draw_eyes(pen: _Pen, look: Look, expression: Expression, blinking: bool, gaze: float) -> None:
    for center in _eye_centers():
        if blinking:
            pen.arc(center, 22, 10, 10, 170, 5)
            continue
        if look.lashes:
            _draw_lashes(pen, center, expression)
        height = 21 * expression.eye_open
        pen.ellipse(center, 24, height, (255, 255, 255))
        iris = 12 * expression.pupil
        pupil_center = (center[0] + GAZE_PX * gaze, center[1] + 2)
        pen.ellipse(pupil_center, iris, min(iris, height - 2), look.eye_color, outline=False)
        pen.ellipse(pupil_center, iris * 0.5, min(iris * 0.5, height - 4), OUTLINE, outline=False)
        pen.ellipse((pupil_center[0] + 4, pupil_center[1] - 4), 3.5, 3.5, (255, 255, 255), outline=False)
        if expression.eye_open < 0.9:   # heavy upper lid for annoyed / deadpan looks
            pen.chord(center, 26, 23, 180, 360, _darker(look.skin, 0.9))


def _draw_brows(pen: _Pen, look: Look, expression: Expression, extra_lift: float) -> None:
    left_eye, right_eye = _eye_centers()
    base = left_eye[1] - 36 - expression.brow_lift - extra_lift
    for side, eye in ((-1, left_eye), (1, right_eye)):
        inner_x, outer_x = eye[0] - side * 22, eye[0] + side * 24
        lift = expression.brow_asymmetry if side > 0 else 0.0
        inner_y = base - expression.brow_tilt - lift
        outer_y = base - 1 - lift
        arch = ((outer_x + inner_x) / 2, min(outer_y, inner_y) - 4)
        pen.line([(outer_x, outer_y), arch, (inner_x, inner_y)], width=12, fill=_darker(look.hair, 0.8))
        for end in ((outer_x, outer_y), (inner_x, inner_y)):
            pen.ellipse(end, 6, 6, _darker(look.hair, 0.8), outline=False)


def _draw_nose(pen: _Pen, look: Look) -> None:
    cx, cy = HEAD_CENTER
    pen.ellipse((cx + 4, cy + 30), 15, 19, _darker(look.skin, 0.93))


def _draw_mustache(pen: _Pen, look: Look) -> None:
    """A bushy walrus mustache: one lobe each side of the nose, drooping at the tips."""
    cx, cy = HEAD_CENTER
    pen.blob([(cx, cy + 44), (cx + 26, cy + 46), (cx + 52, cy + 62), (cx + 60, cy + 84), (cx + 38, cy + 74),
              (cx, cy + 64), (cx - 38, cy + 74), (cx - 60, cy + 84), (cx - 52, cy + 62), (cx - 26, cy + 46)],
             look.hair)


def _draw_mouth(pen: _Pen, expression: Expression, shape: str) -> None:
    cx, cy = HEAD_CENTER
    center = (cx, cy + MOUTH_Y)
    lips = (150, 40, 46)
    if shape == "closed":
        _draw_closed_mouth(pen, center, expression.smile)
    elif shape == "small":
        pen.ellipse(center, 22, 11, lips)
    elif shape == "smile":     # "ee": a wide, shallow opening with the upper teeth showing
        pen.chord((cx, cy + MOUTH_Y - 4), 32, 16, 0, 180, lips)
        pen.rounded_box((cx - 24, cy + MOUTH_Y, cx + 24, cy + MOUTH_Y + 6), 3, (255, 255, 255), outline=False)
    elif shape == "teeth":     # "f"/"v": upper teeth resting on the lower lip
        pen.rounded_box((cx - 24, cy + MOUTH_Y - 8, cx + 24, cy + MOUTH_Y + 8), 7, lips)
        pen.rounded_box((cx - 18, cy + MOUTH_Y - 6, cx + 18, cy + MOUTH_Y + 2), 3, (255, 255, 255), outline=False)
    elif shape == "round":
        pen.ellipse(center, 16, 20, lips)
        pen.ellipse((cx, cy + MOUTH_Y + 8), 9, 7, (220, 90, 100), outline=False)
    else:   # "wide": open with teeth and tongue; a grin opens into a D shape
        if expression.smile > 0.5:
            pen.chord((cx, cy + MOUTH_Y - 12), 34, 36, 0, 180, lips)
            teeth_top = cy + MOUTH_Y - 8
        else:
            pen.ellipse(center, 30, 24, lips)
            teeth_top = cy + MOUTH_Y - 18
        pen.rounded_box((cx - 22, teeth_top, cx + 22, teeth_top + 10), 4, (255, 255, 255), outline=False)
        pen.ellipse((cx, cy + MOUTH_Y + 12), 16, 8, (222, 92, 104), outline=False)


def _draw_closed_mouth(pen: _Pen, center: Tuple[float, float], smile: float) -> None:
    """A curve: up at the corners for a smile, down for a frown, flat for deadpan."""
    width = 30 + 8 * max(0.0, smile)
    bend = abs(smile) * 18 + 1
    if smile >= 0:
        pen.arc((center[0], center[1] - bend), width, bend, 20, 160, 5)
    else:
        pen.arc((center[0], center[1] + bend), width, bend, 200, 340, 5)


def _draw_blush(pen: _Pen, look: Look) -> None:
    cx, cy = HEAD_CENTER
    for side in (-1, 1):
        pen.ellipse((cx + side * 70, cy + 44), 20, 10, _mix(look.skin, (235, 110, 120), 0.45), outline=False)


def _draw_glasses(pen: _Pen) -> None:
    for center in _eye_centers():
        x, y = center
        pen.rounded_box((x - 34, y - 26, x + 34, y + 26), 12, None)
        pen.line([(x + 14, y - 18), (x + 24, y - 8)], width=4, fill=(255, 255, 255))   # lens glint
    left, right = _eye_centers()
    pen.line([(left[0] + 34, left[1] - 4), (right[0] - 34, right[1] - 4)], width=5)


def _draw_sweat(pen: _Pen) -> None:
    cx, cy = HEAD_CENTER
    x, y = cx + HEAD_RX - 22, cy - 60
    pen.polygon([(x, y - 22), (x + 12, y), (x, y + 10), (x - 12, y)], (140, 200, 255))


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

def _arm(pen: _Pen, look: Look, path: List[Tuple[float, float]], hand: Tuple[float, float],
         finger_to: Optional[Tuple[float, float]] = None) -> None:
    """A sleeve along `path` ending in a cuff and a round hand, optionally pointing a finger.
    Without a jacket the sleeve is short: the forearm (the path's last leg) is bare."""
    if look.jacket:
        pen.line(path, width=ARM_PX + OUTLINE_PX * 2)
        pen.line(path, width=ARM_PX, fill=look.jacket)
        pen.ellipse(path[-1], ARM_PX / 2 - 2, ARM_PX / 2 - 2, look.shirt)
    else:
        upper_arm, forearm = path[:-1], path[-2:]
        bare_px = ARM_PX - 10
        pen.line(forearm, width=bare_px + OUTLINE_PX * 2)
        pen.line(forearm, width=bare_px, fill=look.skin)
        pen.line(upper_arm, width=ARM_PX + OUTLINE_PX * 2)
        pen.line(upper_arm, width=ARM_PX, fill=look.shirt)
        pen.ellipse(path[-2], ARM_PX / 2 + 2, ARM_PX / 2 + 2, look.shirt)
    _draw_hand(pen, look, hand, finger_to)


THUMB_REACH = 30                # px from the palm's centre to the thumb's tip


def _draw_hand(pen: _Pen, look: Look, hand: Tuple[float, float], finger_to: Optional[Tuple[float, float]]) -> None:
    """A fist with a thumb on the side nearest the body, and optionally one raised finger."""
    x, y = hand
    inward = 1 if x < CANVAS_W / 2 else -1
    thumb_tip = (x + inward * THUMB_REACH, y - 12)
    _draw_finger(pen, look, hand, thumb_tip)
    if finger_to:
        _draw_finger(pen, look, hand, finger_to)
    pen.ellipse(hand, HAND_R, HAND_R, look.skin)
    for knuckle in (-9, 1, 11):
        pen.line([(x + knuckle, y - 12), (x + knuckle, y - 2)], width=3, fill=_darker(look.skin, 0.7))


FINGER_PX = 18


def _draw_finger(pen: _Pen, look: Look, start: Tuple[float, float], tip: Tuple[float, float]) -> None:
    radius = FINGER_PX / 2
    pen.ellipse(tip, radius + OUTLINE_PX, radius + OUTLINE_PX, OUTLINE, outline=False)
    pen.line([start, tip], width=FINGER_PX + OUTLINE_PX * 2)
    pen.line([start, tip], width=FINGER_PX, fill=look.skin)
    pen.ellipse(tip, radius, radius, look.skin, outline=False)


def _draw_gesture(pen: _Pen, look: Look, gesture: str) -> None:
    if gesture == "explain":     # an open palm held out in front of the chest
        _arm(pen, look, [RIGHT_SHOULDER, (450, 650), (392, 590)], (370, 574))
    elif gesture == "point":     # index finger raised: "fact!"
        _arm(pen, look, [RIGHT_SHOULDER, (470, 560), (462, 430)], (460, 408), finger_to=(458, 346))
    elif gesture == "raise":     # both hands up by the face
        _arm(pen, look, [LEFT_SHOULDER, (70, 500), (84, 380)], (86, 356))
        _arm(pen, look, [RIGHT_SHOULDER, (490, 500), (476, 380)], (474, 356))
    elif gesture == "shrug":     # forearms out, palms up
        _arm(pen, look, [LEFT_SHOULDER, (96, 640), (52, 572)], (40, 552))
        _arm(pen, look, [RIGHT_SHOULDER, (464, 640), (508, 572)], (520, 552))
    elif gesture == "cross":     # arms folded across the chest, elbows at the sides
        _arm(pen, look, [LEFT_SHOULDER, (128, 640), (372, 628)], (384, 624))
        _arm(pen, look, [RIGHT_SHOULDER, (432, 676), (190, 668)], (178, 664))
