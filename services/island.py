"""The Stone Head's island: a painted sky and sea behind the cast, and the hill they stand on."""

import os
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import reel_style as style

SEA_Y, HILL_Y = 1290, 1665      # where the sea and the hill start, in the 1080x1920 frame
CLOUD_STRIP_HEIGHT = 900
SKY = ((58, 150, 232), (190, 230, 250))
SEA = ((38, 132, 190), (22, 92, 150))
GRASS = ((126, 190, 78), (62, 128, 52))


def sky_and_sea(out_dir: str) -> str:
    path = os.path.join(out_dir, "island_sky.png")
    if not os.path.isfile(path):
        frame = Image.new("RGB", (style.FRAME_W, style.FRAME_H))
        frame.paste(_gradient(style.FRAME_W, SEA_Y, *SKY), (0, 0))
        frame.paste(_gradient(style.FRAME_W, style.FRAME_H - SEA_Y, *SEA), (0, SEA_Y))
        _glints(frame)
        frame.save(path)
    return path


def clouds(out_dir: str) -> str:
    """A strip two frames wide whose halves match, so it can scroll forever."""
    path = os.path.join(out_dir, "island_clouds.png")
    if not os.path.isfile(path):
        half = Image.new("RGBA", (style.FRAME_W, CLOUD_STRIP_HEIGHT), (255, 255, 255, 0))
        for x, y, size in ((200, 210, 95), (800, 560, 120), (330, 800, 70)):
            half.alpha_composite(_cloud(size), (x - 2 * size, y - size))
        strip = Image.new("RGBA", (style.FRAME_W * 2, CLOUD_STRIP_HEIGHT), (255, 255, 255, 0))
        strip.paste(half, (0, 0))
        strip.paste(half, (style.FRAME_W, 0))
        strip.save(path)
    return path


@lru_cache(maxsize=1)
def hill(layer_top: int) -> Image.Image:
    """The grassy foreground, for a layer that starts at `layer_top`."""
    width, height, crest = style.FRAME_W, style.FRAME_H - layer_top, HILL_Y - layer_top
    mask = Image.new("L", (width, height), 0)
    pen = ImageDraw.Draw(mask)
    pen.ellipse([-260, crest, width + 260, height + 700], fill=255)
    rng = np.random.default_rng(3)
    for x in range(0, width, 9):        # blades of grass along the crest
        top = _crest_at(x, crest, height)
        pen.polygon([(x - 6, top + 14), (x + 6, top + 14), (x + rng.integers(-8, 9), top - rng.integers(8, 26))], fill=255)
    grass = _gradient(width, height - crest + 30, *GRASS)
    land = Image.new("RGBA", (width, height), GRASS[1] + (255,))
    land.paste(grass, (0, crest - 30))
    land.putalpha(mask)
    return land


def _crest_at(x: float, crest: float, height: float) -> float:
    radius_x, radius_y = (style.FRAME_W + 520) / 2, (height + 700 - crest) / 2
    return crest + radius_y * (1 - (1 - ((x - style.FRAME_W / 2) / radius_x) ** 2) ** 0.5)


def _gradient(width: int, height: int, top: Tuple[int, int, int], bottom: Tuple[int, int, int]) -> Image.Image:
    share = np.linspace(0, 1, height)[:, None, None]
    rows = np.array(top) * (1 - share) + np.array(bottom) * share
    return Image.fromarray(rows.astype(np.uint8)).resize((width, height))


def _glints(frame: Image.Image) -> None:
    rng = np.random.default_rng(5)
    shine = Image.new("RGBA", frame.size, (255, 255, 255, 0))
    pen = ImageDraw.Draw(shine)
    for _ in range(70):
        x, y = rng.integers(0, style.FRAME_W), rng.integers(SEA_Y + 12, HILL_Y + 60)
        length = 14 + (y - SEA_Y) // 8
        pen.rounded_rectangle([x, y, x + length, y + 4], radius=2, fill=(255, 255, 255, 60))
    frame.paste(shine, (0, 0), shine)


def _cloud(size: int) -> Image.Image:
    puffs: List[Tuple[float, float, float]] = [(1.0, 1.3, 0.5), (1.7, 1.05, 0.7), (2.4, 1.2, 0.6), (3.0, 1.35, 0.45)]
    cloud = Image.new("RGBA", (size * 4, size * 2), (255, 255, 255, 0))
    pen = ImageDraw.Draw(cloud)
    for x, y, radius in puffs:
        pen.ellipse([(x - radius) * size, (y - radius) * size, (x + radius) * size, (y + radius) * size], fill=(255, 255, 255, 225))
    return cloud.filter(ImageFilter.GaussianBlur(size * 0.07))
