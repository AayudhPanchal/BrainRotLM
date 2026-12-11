"""
Turn a generated character picture on a bright green background into an avatar.

Reads public/media/avatars/or_<key>.png and writes <key>.png: 500 x 500, background removed.
Then add the character to config/avatars.py, so the mouth, eyes and head can move.

    python scripts/cut_out_avatar.py pam oscar
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.avatars import AVATAR_DIR, avatar_path  # noqa: E402

SIDE = 500
# How much greener than red and blue a pixel is: below the first it is kept, above the second it is background.
KEPT_GREENNESS, BACKGROUND_GREENNESS = 40, 140


def cut_out(picture: Image.Image) -> Image.Image:
    """The picture without its green background or the green glow along its edges."""
    pixels = np.asarray(picture.convert("RGB")).astype(float)
    red, green, blue = (pixels[..., channel] for channel in range(3))
    red_or_blue = np.maximum(red, blue)
    greenness = green - red_or_blue
    opacity = np.clip((BACKGROUND_GREENNESS - greenness) / (BACKGROUND_GREENNESS - KEPT_GREENNESS), 0, 1)
    tinted = greenness > KEPT_GREENNESS
    clean_green = np.where(tinted, red_or_blue, green)
    result = np.dstack([red, clean_green, blue, opacity * 255]).round().astype(np.uint8)
    return Image.fromarray(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="+", help="characters whose or_<key>.png to cut out")
    for key in parser.parse_args().keys:
        source = os.path.join(AVATAR_DIR, f"or_{key}.png")
        cut_out(Image.open(source)).resize((SIDE, SIDE), Image.LANCZOS).save(avatar_path(key))
        print(f"{source} -> {avatar_path(key)}")


if __name__ == "__main__":
    main()
