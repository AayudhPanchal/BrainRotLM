"""
Icons for the speaker plates: one everyday object per character, drawn in their colour.

    from services.speaker_icons import speaker_icon
    badge = speaker_icon("dwight", (255, 213, 79), 160)

Add an icon by writing a function that draws on a 100 x 100 canvas and listing it in ICONS.
A character without one gets the first letter of their name.
"""

from functools import lru_cache
from typing import Callable, Dict, Tuple

from PIL import Image, ImageDraw

from config.characters import character
from services.visual_cards import load_font

UNIT = 8                        # the 100 x 100 canvas is drawn at this many times its size, then scaled down
INK, PAPER = (24, 26, 34), (250, 248, 240)
RGB = Tuple[int, int, int]


class _Canvas:
    """Drawing helpers in 0-100 coordinates."""

    def __init__(self, pen: ImageDraw.ImageDraw):
        self._pen = pen

    @staticmethod
    def _scaled(points):
        return [(x * UNIT, y * UNIT) for x, y in points]

    def ellipse(self, left, top, right, bottom, fill):
        self._pen.ellipse(self._scaled([(left, top), (right, bottom)]), fill=fill, outline=INK, width=2 * UNIT)

    def box(self, left, top, right, bottom, fill, radius=4):
        self._pen.rounded_rectangle(self._scaled([(left, top), (right, bottom)]), radius * UNIT, fill=fill,
                                    outline=INK, width=2 * UNIT)

    def shape(self, points, fill):
        points = self._scaled(points)
        self._pen.polygon(points, fill=fill)
        self._pen.line([*points, points[0]], fill=INK, width=2 * UNIT, joint="curve")

    def line(self, points, fill=INK, width=3):
        self._pen.line(self._scaled(points), fill=fill, width=width * UNIT, joint="curve")


def _mug(canvas: _Canvas) -> None:
    canvas.ellipse(58, 40, 82, 68, PAPER)
    canvas.ellipse(64, 46, 76, 62, (120, 190, 225))
    canvas.box(28, 34, 68, 78, PAPER, radius=7)
    canvas.line([(38, 28), (41, 22), (38, 16)])
    canvas.line([(54, 28), (57, 22), (54, 16)])


def _beet(canvas: _Canvas) -> None:
    for tip in ((30, 14), (50, 10), (70, 14)):
        canvas.line([(50, 42), tip], fill=(60, 140, 70), width=6)
        canvas.ellipse(tip[0] - 8, tip[1] - 6, tip[0] + 8, tip[1] + 12, (86, 176, 90))
    canvas.shape([(44, 72), (56, 72), (50, 92)], (150, 34, 92))
    canvas.ellipse(26, 36, 74, 80, (176, 42, 108))


def _paper_plane(canvas: _Canvas) -> None:
    canvas.shape([(12, 48), (88, 16), (62, 82), (44, 60)], PAPER)
    canvas.shape([(88, 16), (44, 60), (46, 84)], (214, 220, 226))


def _paintbrush(canvas: _Canvas) -> None:
    canvas.ellipse(14, 34, 78, 86, (236, 206, 160))
    for (x, y), color in (((28, 48), (229, 80, 80)), ((48, 42), (70, 140, 220)), ((32, 68), (90, 180, 100))):
        canvas.ellipse(x - 6, y - 6, x + 6, y + 6, color)
    canvas.line([(54, 66), (86, 16)], width=6)
    canvas.shape([(46, 78), (50, 62), (59, 68)], (229, 80, 80))


def _calculator(canvas: _Canvas) -> None:
    canvas.box(26, 12, 74, 88, (74, 80, 98), radius=7)
    canvas.box(33, 19, 67, 36, (190, 224, 196), radius=3)
    for row in range(3):
        for column in range(3):
            x, y = 33 + column * 12, 43 + row * 14
            canvas.box(x, y, x + 9, y + 9, PAPER, radius=2)


def _bean_sprout(canvas: _Canvas) -> None:
    canvas.line([(50, 88), (46, 60), (54, 40)], (226, 226, 190), width=7)
    canvas.ellipse(28, 18, 54, 42, (110, 176, 92))
    canvas.ellipse(50, 14, 78, 40, (140, 200, 110))


ICONS: Dict[str, Callable[[_Canvas], None]] = {
    "michael": _mug, "dwight": _beet, "jim": _paper_plane, "pam": _paintbrush, "oscar": _calculator,
    "creed": _bean_sprout,
}


@lru_cache(maxsize=64)
def speaker_icon(key: str, color: RGB, size: int) -> Image.Image:
    """A round badge in the character's colour with their icon on it."""
    side = 100 * UNIT
    image = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    pen.ellipse([UNIT, UNIT, side - UNIT, side - UNIT], fill=color, outline=PAPER, width=4 * UNIT)
    if key in ICONS:
        symbol = Image.new("RGBA", image.size, (0, 0, 0, 0))
        ICONS[key](_Canvas(ImageDraw.Draw(symbol)))
        small = symbol.resize((int(side * 0.74),) * 2, Image.LANCZOS)
        image.alpha_composite(small, (int(side * 0.13),) * 2)
    else:
        pen.text((side // 2, side // 2), character(key).name[0], font=load_font(50 * UNIT, "heavy"), fill=INK, anchor="mm")
    return image.resize((size, size), Image.LANCZOS)
