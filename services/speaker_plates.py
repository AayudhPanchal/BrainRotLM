"""
Speaker plates: the cast on screen as animated name plates instead of drawn figures.

Each character gets a plate in their colour. The speaker's plate steps forward with a live
waveform of their voice; everyone else's dims and shows how they react. Any number of
characters fits: plates are laid out in rows of up to four.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

from PIL import Image, ImageDraw

from config import reel_style as style
from config.characters import character, speaker_color
from core.scene_plan import reaction_of
from services.character_animator import CharacterStage, _rounded_to
from services.speaker_icons import speaker_icon
from services.visual_cards import load_font

PLATES_PER_ROW = 4
SIDE_MARGIN, GAP = 50, 24
PLATE_ASPECT = 0.74             # height / width
PLATES_CENTER_Y = 350           # middle of the block of plates, inside the character layer
BARS = 15
WAVE_SHARE = 0.20               # of the plate's height
ICON_SHARE = 0.48               # of the plate's height
BAR_LEVELS = 12                 # bar heights are rounded, so plates can be cached
SCALE_STEP = 0.01
BACKGROUND = (16, 18, 26, 235)
LISTENER_OPACITY = 0.88

REACTIONS = {"neutral": "nods along", "deadpan": "stares at camera", "proud": "looks smug",
             "sarcastic": "rolls eyes", "nervous": "sweats", "annoyed": "sighs", "confused": "squints", "excited": "lights up", "shocked": "gasps"}


@dataclass(frozen=True)
class _Plate:
    key: str
    width: int
    scale: float
    bars: Tuple[int, ...]       # waveform heights while speaking; empty while listening
    reaction: str


class SpeakerPlates(CharacterStage):
    """Same timing and motion as the character stage, drawn as plates."""

    def _frame(self, t: float, timeline, mouths, loudness, blinks) -> Image.Image:
        canvas = Image.new("RGBA", (style.FRAME_W, self.layout.height), (0, 0, 0, 0))
        current = self._current(timeline, t)
        previous = timeline[current.index - 1] if current and current.index > 0 else None
        for slot, key in enumerate(self.cast):
            speaking = current is not None and current.speaker == key
            scale = self._scale(key, t, current, previous) / self.layout.speaker_scale
            plate = _draw_plate(_Plate(
                key=key, width=self._plate_width(), scale=_rounded_to(scale, SCALE_STEP),
                bars=_waveform(loudness, t) if speaking else (),
                reaction="" if speaking or current is None else REACTIONS[reaction_of(key, current.scene)],
            ))
            x, y = self._slot_center(slot)
            if speaking:
                x += self._shake(t, current)
                y -= self.motion.bob_px * loudness.level_at(t)
            canvas.alpha_composite(plate, (max(0, int(x - plate.width / 2)), int(y - plate.height / 2)))
        return canvas

    @staticmethod
    def _current(timeline, t: float):
        started = [line for line in timeline if line.start <= t]
        if started:
            return started[-1]
        return timeline[0] if timeline else None

    def _columns(self) -> int:
        if len(self.cast) <= PLATES_PER_ROW:
            return len(self.cast)
        return -(-len(self.cast) // 2)      # two rows

    def _plate_width(self) -> int:
        columns = max(2, self._columns())
        return (style.FRAME_W - 2 * SIDE_MARGIN - (columns - 1) * GAP) // columns

    def _slot_center(self, slot: int) -> Tuple[float, float]:
        row, column = divmod(slot, self._columns())
        in_row = min(self._columns(), len(self.cast) - row * self._columns())
        row_width = in_row * self._plate_width() + (in_row - 1) * GAP
        left = (style.FRAME_W - row_width) / 2
        x = left + column * (self._plate_width() + GAP) + self._plate_width() / 2
        rows = -(-len(self.cast) // self._columns())
        row_height = _plate_height(self._plate_width()) + GAP
        return x, PLATES_CENTER_Y + (row - (rows - 1) / 2) * row_height


def _plate_height(width: int) -> int:
    return round(width * PLATE_ASPECT)


def _waveform(loudness, t: float) -> Tuple[int, ...]:
    """The voice's loudness over the last few frames, mirrored around the middle bar."""
    middle = BARS // 2
    levels = [loudness.level_at(t - abs(bar - middle) / style.FPS) for bar in range(BARS)]
    return tuple(round(level * BAR_LEVELS) for level in levels)


@lru_cache(maxsize=512)
def _draw_plate(plate: _Plate) -> Image.Image:
    color = _rgb(speaker_color(plate.key))
    speaking = bool(plate.bars)
    height = _plate_height(plate.width)
    image = Image.new("RGBA", (plate.width, height), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle([3, 3, plate.width - 4, height - 4], radius=height // 5, fill=BACKGROUND,
                          outline=color, width=8 if speaking else 4)
    middle = plate.width // 2
    icon = speaker_icon(plate.key, color, round(height * ICON_SHARE))
    image.alpha_composite(icon, (middle - icon.width // 2, round(height * 0.06)))
    name_y, detail_y = height * 0.66, height * 0.84
    pen.text((middle, name_y), character(plate.key).name.upper(), font=load_font(plate.width // 8, "heavy"),
             fill=color, anchor="mm")
    if speaking:
        _draw_waveform(pen, plate.bars, plate.width, detail_y, color)
    elif plate.reaction:
        pen.text((middle, detail_y), plate.reaction, font=load_font(plate.width // 10), fill=(255, 255, 255), anchor="mm")
    if not speaking:
        image.putalpha(image.getchannel("A").point(lambda alpha: int(alpha * LISTENER_OPACITY)))
    size = (round(plate.width * plate.scale), round(height * plate.scale))
    return image.resize(size, Image.LANCZOS)


def _draw_waveform(pen: ImageDraw.ImageDraw, bars: Tuple[int, ...], width: int, center_y: float, color) -> None:
    spacing = (width - 90) / len(bars)
    thickness = min(5, spacing * 0.35)
    for index, level in enumerate(bars):
        x = 45 + spacing * (index + 0.5)
        half = 4 + (_plate_height(width) * WAVE_SHARE / 2 - 4) * level / BAR_LEVELS
        pen.rounded_rectangle([x - thickness, center_y - half, x + thickness, center_y + half], radius=thickness, fill=color)


def _rgb(hex_color: str) -> Tuple[int, int, int]:
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
