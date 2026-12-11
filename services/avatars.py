"""
Characters animated from a finished picture (config/avatars.py).

The mouth is painted out of the picture and redrawn as the lips move (avatar_mouth.py), the jaw
drops with it, the eyes blink, and the head tilts and nods. Arms and eyebrows stay as they are.
"""

import math
from dataclasses import replace
from functools import lru_cache
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config.avatars import Avatar, Spot, avatar_of, avatar_path
from services.avatar_mouth import mouth_drawing
from services.character_rig import CANVAS_H, CANVAS_W, EXPRESSIONS, OUTLINE, Pose, as_sticker

Color = Tuple[int, int, int]

PICTURE_SIDE = 500
PICTURE_SCALE = 1.25            # the picture's size on the canvas
HEAD_TILT_SHARE = 0.4           # a picture bends less gracefully than the rig, so it tilts less
PATCH_BLUR = 1.5                # softens the edge of a painted-out oval
EYELID_PX, SMOOTHING = 3, 4
STRIP_PX = 4                    # the jaw and neck bend in strips this tall
JAW_DROP = 0.14                 # of the mouth's width, when wide open


def draw_avatar(key: str, pose: Pose, mirrored: bool = False) -> Image.Image:
    """The character in `pose` as an RGBA CANVAS_W x CANVAS_H image (cached)."""
    visible = Pose(emotion=pose.emotion, smooth_lips=pose.lips, blinking=pose.blinking,
                   head_tilt=pose.head_tilt * HEAD_TILT_SHARE, head_drop=pose.head_drop)
    return _draw_cached(key, visible, mirrored)


@lru_cache(maxsize=128)
def _draw_cached(key: str, pose: Pose, mirrored: bool) -> Image.Image:
    picture = _with_face(key, replace(pose, head_tilt=0.0, head_drop=0.0))
    if pose.head_tilt or pose.head_drop or pose.lips.open:
        picture = _with_head_moved(picture, avatar_of(key), pose)
    image = as_sticker(_on_canvas(picture))
    return image.transpose(Image.FLIP_LEFT_RIGHT) if mirrored else image


def _on_canvas(picture: Image.Image) -> Image.Image:
    """The picture enlarged, standing on the bottom edge of the canvas."""
    side = round(PICTURE_SIDE * PICTURE_SCALE)
    overhang = (side - CANVAS_W) // 2
    enlarged = picture.resize((side, side), Image.LANCZOS).crop((overhang, 0, overhang + CANVAS_W, side))
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    canvas.paste(enlarged, (0, CANVAS_H - side))
    return canvas


# ---------------------------------------------------------------------------
# The face
# ---------------------------------------------------------------------------

@lru_cache(maxsize=128)
def _with_face(key: str, pose: Pose) -> Image.Image:
    avatar = avatar_of(key)
    picture, skin = _without_mouth(key)
    picture = picture.copy()
    if pose.blinking:
        for eye in avatar.eyes:
            picture = _eye_shut(picture, eye)
    return _with_mouth(picture, avatar, pose, skin)


@lru_cache(maxsize=16)
def _without_mouth(key: str) -> Tuple[Image.Image, Color]:
    """The picture with its mouth painted out, and the colour of the skin there."""
    picture = Image.open(avatar_path(key)).convert("RGBA")
    mouth = avatar_of(key).mouth
    return _painted_out(picture, mouth), _color_around(picture, mouth)


def _with_mouth(picture: Image.Image, avatar: Avatar, pose: Pose, skin: Color) -> Image.Image:
    expression = EXPRESSIONS.get(pose.emotion, EXPRESSIONS["neutral"])
    mouth = mouth_drawing(avatar.mouth_width, pose.lips, expression.smile, skin)
    mouth = mouth.rotate(-avatar.mouth_tilt, resample=Image.BICUBIC)
    x, y = avatar.mouth.center
    picture.alpha_composite(mouth, (round(x - mouth.width / 2), round(y - mouth.height / 2)))
    return picture


def _eye_shut(picture: Image.Image, eye: Spot) -> Image.Image:
    picture = _painted_out(picture, eye)
    x, y = eye.center
    lid = _eyelid(round(eye.rx * 2), round(eye.ry * 2))
    picture.alpha_composite(lid, (round(x - eye.rx), round(y - eye.ry)))
    return picture


def _eyelid(width: int, height: int) -> Image.Image:
    """The curved line of a shut eye, drawn large and scaled down so it is smooth."""
    large = Image.new("RGBA", (width * SMOOTHING, height * SMOOTHING), (0, 0, 0, 0))
    ImageDraw.Draw(large).arc([0, 0, large.width - 1, large.height - 1], 20, 160, fill=OUTLINE,
                              width=EYELID_PX * SMOOTHING)
    return large.resize((width, height), Image.LANCZOS)


def _painted_out(picture: Image.Image, spot: Spot) -> Image.Image:
    """The picture with an oval filled with the colour of the skin around it."""
    skin = Image.new("RGBA", picture.size, (*_color_around(picture, spot), 255))
    mask = _oval_mask(picture.size, spot).filter(ImageFilter.GaussianBlur(PATCH_BLUR))
    return Image.composite(skin, picture, mask)


def _color_around(picture: Image.Image, spot: Spot) -> Color:
    """The typical colour in a thin ring around the oval. A median, so thin dark lines do not count."""
    inside = np.asarray(_oval_mask(picture.size, spot)) > 0
    nearby = np.asarray(_oval_mask(picture.size, replace(spot, rx=spot.rx + 5, ry=spot.ry + 5))) > 0
    ring = np.asarray(picture.convert("RGB"))[nearby & ~inside]
    return tuple(int(channel) for channel in np.median(ring, axis=0))


def _oval_mask(size: Tuple[int, int], spot: Spot) -> Image.Image:
    mask = Image.new("L", size, 0)
    x, y = spot.center
    ImageDraw.Draw(mask).ellipse([x - spot.rx, y - spot.ry, x + spot.rx, y + spot.ry], fill=255)
    return mask


# ---------------------------------------------------------------------------
# The head
# ---------------------------------------------------------------------------

def _with_head_moved(picture: Image.Image, avatar: Avatar, pose: Pose) -> Image.Image:
    """The head tilted and dropped, and the jaw lowered as the mouth opens. The neck bends, so nothing tears."""
    width, height = picture.size
    jaw_drop = JAW_DROP * avatar.mouth_width * pose.lips.open

    def source(x: float, y: float) -> Tuple[float, float]:
        """Where the pixel shown at (x, y) comes from."""
        share = _share_of_head_motion(y, avatar)
        angle = math.radians(pose.head_tilt * share)
        lowered = pose.head_drop * share + jaw_drop * _share_of_jaw_drop(y, avatar)
        dx, dy = x - avatar.neck[0], y - lowered - avatar.neck[1]
        return (avatar.neck[0] + dx * math.cos(angle) + dy * math.sin(angle),
                avatar.neck[1] - dx * math.sin(angle) + dy * math.cos(angle))

    edges = [0, *range(int(avatar.mouth.center[1]), int(avatar.shoulder_y), STRIP_PX), int(avatar.shoulder_y), height]
    mesh = []
    for top, bottom in zip(edges, edges[1:]):
        corners = (source(0, top), source(0, bottom), source(width, bottom), source(width, top))
        mesh.append(((0, top, width, bottom), tuple(value for corner in corners for value in corner)))
    return picture.transform(picture.size, Image.MESH, mesh, resample=Image.BICUBIC)


def _share_of_head_motion(y: float, avatar: Avatar) -> float:
    """1 above the chin, 0 below the shoulders, easing in between."""
    below_chin = (y - avatar.chin_y) / (avatar.shoulder_y - avatar.chin_y)
    still = min(1.0, max(0.0, below_chin))
    return 1 - still * still * (3 - 2 * still)


def _share_of_jaw_drop(y: float, avatar: Avatar) -> float:
    """0 at the mouth, 1 at the chin, and fading away down the neck."""
    if y >= avatar.chin_y:
        return _share_of_head_motion(y, avatar)
    mouth_y = avatar.mouth.center[1]
    return max(0.0, (y - mouth_y) / (avatar.chin_y - mouth_y))
