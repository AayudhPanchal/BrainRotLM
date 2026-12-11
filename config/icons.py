"""The icons cards can show: emoji pictures in assets/emoji, named by Unicode code point."""

import os
from functools import lru_cache
from typing import List, Optional

EMOJI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "emoji")
VARIATION_SELECTOR = "\ufe0f"


def icon_file(emoji: str) -> Optional[str]:
    """The picture of `emoji`, or None if there isn't one."""
    name = "-".join(f"{ord(char):x}" for char in emoji.strip() if char != VARIATION_SELECTOR)
    path = os.path.join(EMOJI_DIR, f"{name}.png")
    return path if name and os.path.isfile(path) else None


@lru_cache(maxsize=1)
def available_icons() -> List[str]:
    names = sorted(os.path.splitext(file)[0] for file in os.listdir(EMOJI_DIR) if file.endswith(".png"))
    return [chr(int(name, 16)) for name in names if name != "moai" and "-" not in name]
