"""
A stage for a big character with a small one living on its head (the Stone Head and the seagull).

The big one stands to the right, its whole face clear of Instagram's caption and buttons. The
small one sits on its head, and flies down to shout in its face on excited lines. On a silent
stare the camera pushes in on a face that does not react at all, and the small one's hope fades.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import List

from PIL import Image, ImageFilter

from config import reel_style as style
from config.characters import character
from core.scene_plan import CLOSE_UP, PUNCH_IN
from services import island
from services.character_animator import CharacterStage, StageLayout, _ease_out, _rounded_to
from services.character_rig import CANVAS_H, CANVAS_W
from services.figures import GULL_FEET_Y, PAINT_SCALE, STONE_HEAD_TOP, FigurePose, draw_figure, figure_pose

LAYER_TOP = 640
HOST_X, HOST_FLOOR = 660, 1720 - LAYER_TOP      # where the big one's canvas is centred, and its base
HOST_SCALE, PUSH_IN, PUSH_IN_SECONDS = 0.95, 0.22, 1.0
PERCHED_SCALE, IN_FACE_SCALE = 0.46, 0.58
IN_FACE = (215, 1440 - LAYER_TOP)               # the small one's feet when it is shouting at the big one
FLIGHT_SECONDS, FLIGHT_ARC_PX, FLAPS_PER_SECOND = 0.4, 90, 9
FEET_OVERLAP, RUMBLE_PX, HOP_PX, HOVER_PX = 10, 5.0, 26.0, 8.0
REALISATION_SECONDS = 1.4       # into the stare, the small one's hope fades
SCALE_STEP, SHADOW_BLUR, SHADOW_OPACITY = 0.02, 12, 0.55


@dataclass(frozen=True)
class _Spot:
    """Where the small one is: its feet, its size, and how much of the way down to the face (0-1)."""
    x: float
    y: float
    scale: float
    descent: float
    flying: bool


class PerchedStage(CharacterStage):

    def __init__(self, cast: List[str], on_hill: bool = False):
        super().__init__(cast, layout=StageLayout(top=LAYER_TOP, height=style.FRAME_H - LAYER_TOP))
        self.perched = next(key for key in self.cast if character(key).sits_on)
        self.host = character(self.perched).sits_on
        self.on_hill = on_hill

    def _frame(self, t: float, timeline, mouths, loudness, blinks) -> Image.Image:
        canvas = Image.new("RGBA", (style.FRAME_W, self.layout.height), (0, 0, 0, 0))
        current = max((line for line in timeline if line.start <= t), key=lambda line: line.start, default=timeline[0])
        previous = timeline[current.index - 1] if current.index else None
        spot = self._spot(t, current, previous, loudness)

        for key in (self.host, self.perched):
            pose = self._pose(key, t, current, mouths, loudness, blinks[key])
            if key == self.host:
                self._draw_host(canvas, FigurePose(mouth=pose.mouth), t, current, loudness)
                if self.on_hill:
                    canvas.alpha_composite(island.hill(LAYER_TOP))
            else:
                self._draw_perched(canvas, self._perched_pose(pose, t, current, spot), t, current, spot)
        return canvas

    # --- the big one -------------------------------------------------------------

    def _draw_host(self, canvas: Image.Image, pose: FigurePose, t: float, current, loudness) -> None:
        sprite = _sprite(self.host, pose, _rounded_to(self._host_scale(t, current), SCALE_STEP))
        rumble = RUMBLE_PX * loudness.level_at(t) if current.speaker == self.host else 0
        canvas.alpha_composite(sprite, (int(HOST_X - sprite.width / 2), int(HOST_FLOOR - rumble - sprite.height)))

    @staticmethod
    def _host_scale(t: float, current) -> float:
        if current.scene.framing != CLOSE_UP:
            return HOST_SCALE
        progress = min(1.0, max(0.0, (t - current.start) / PUSH_IN_SECONDS))
        return HOST_SCALE + PUSH_IN * _ease_out(progress)

    # --- the small one -----------------------------------------------------------

    def _spot(self, t: float, current, previous, loudness) -> _Spot:
        descent = self._descent(t, current, previous)
        flying = 0.0 < descent < 1.0
        host_scale = self._host_scale(t, current)
        perch_x = HOST_X + (STONE_HEAD_TOP[0] - CANVAS_W / 2) * host_scale
        perch_y = HOST_FLOOR - (CANVAS_H - STONE_HEAD_TOP[1]) * host_scale + FEET_OVERLAP
        x = perch_x + (IN_FACE[0] - perch_x) * descent
        y = perch_y + (IN_FACE[1] - perch_y) * descent - FLIGHT_ARC_PX * 4 * descent * (1 - descent)
        if current.speaker == self.perched:
            y -= HOP_PX * loudness.level_at(t)
        elif descent == 1.0:
            y -= HOVER_PX * self._breath(self.perched, t) / self.motion.breath_px
        return _Spot(x, y, PERCHED_SCALE + (IN_FACE_SCALE - PERCHED_SCALE) * descent, descent, flying)

    def _descent(self, t: float, current, previous) -> float:
        was, now = self._is_in_face(previous), self._is_in_face(current)
        if was == now:
            return 1.0 if now else 0.0
        progress = _ease_out(min(1.0, max(0.0, (t - current.start) / FLIGHT_SECONDS)))
        return progress if now else 1.0 - progress

    def _is_in_face(self, line) -> bool:
        """It flies down for its punch-in lines (never the opening one) and stays for a stare."""
        if line is None or line.index == 0:
            return False
        return line.scene.framing == CLOSE_UP or (line.speaker == self.perched and line.scene.framing == PUNCH_IN)

    @staticmethod
    def _perched_pose(pose, t: float, current, spot: _Spot) -> FigurePose:
        figure = replace(figure_pose(pose), faces_right=spot.descent > 0.5)
        hovering = spot.flying or spot.descent == 1.0
        if hovering:
            figure = replace(figure, wings="up" if int(t * FLAPS_PER_SECOND) % 2 else "out")
        if current.scene.framing == CLOSE_UP:
            hope_is_fading = t - current.start > REALISATION_SECONDS
            figure = replace(figure, emotion="nervous" if hope_is_fading else "excited")
        return figure

    def _draw_perched(self, canvas: Image.Image, pose: FigurePose, t: float, current, spot: _Spot) -> None:
        scale = spot.scale
        if current.speaker == self.perched:
            scale += self._punch_in(t, current) / 2
        sprite = _sprite(self.perched, pose, _rounded_to(scale, SCALE_STEP))
        shake = self._shake(t, current) if current.speaker == self.perched else 0
        feet = GULL_FEET_Y / CANVAS_H * sprite.height
        canvas.alpha_composite(sprite, (int(spot.x + shake - sprite.width / 2), int(spot.y - feet)))


@lru_cache(maxsize=96)
def _sprite(key: str, pose: FigurePose, scale: float) -> Image.Image:
    """The figure at `scale` times the canvas size, with a soft shadow behind it."""
    figure = draw_figure(key, pose)
    size = (round(figure.width * scale / PAINT_SCALE), round(figure.height * scale / PAINT_SCALE))
    figure = figure.resize(size, Image.LANCZOS)
    shadow = Image.new("RGBA", size, (10, 20, 40, 0))
    shadow.putalpha(figure.getchannel("A").filter(ImageFilter.GaussianBlur(SHADOW_BLUR)).point(lambda a: int(a * SHADOW_OPACITY)))
    shadow.alpha_composite(figure)
    return shadow
