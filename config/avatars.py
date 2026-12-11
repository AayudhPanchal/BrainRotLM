"""
Characters shown as a finished picture instead of being drawn by the rig.

Each picture is a 500 x 500 PNG with a transparent background, waist up, the body running off
the bottom edge: public/media/avatars/<key>.png. An Avatar says where the parts that move are,
in the picture's own pixels. A character without one, or whose picture is missing, is drawn
from their Look in config/characters.py.
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

Point = Tuple[float, float]

AVATAR_DIR = "public/media/avatars"


@dataclass(frozen=True)
class Spot:
    """An oval on the face."""
    center: Point
    rx: float
    ry: float


@dataclass(frozen=True)
class Avatar:
    mouth: Spot             # covers the whole mouth: it is painted out and redrawn while talking
    mouth_width: float
    eyes: Tuple[Spot, Spot]
    neck: Point             # what the head tilts about
    chin_y: float           # everything above moves with the head...
    shoulder_y: float       # ...and everything below stays still
    mouth_tilt: float = 0.0     # degrees clockwise


AVATARS: Dict[str, Avatar] = {
    "michael": Avatar(mouth=Spot((250, 230), 40, 18), mouth_width=54,
                      eyes=(Spot((223, 168), 18, 8), Spot((276, 168), 18, 8)),
                      neck=(250, 268), chin_y=262, shoulder_y=300),
    "dwight": Avatar(mouth=Spot((261, 193), 23, 12), mouth_width=36,
                     eyes=(Spot((237, 141), 15, 6), Spot((283, 141), 15, 6)),
                     neck=(262, 228), chin_y=222, shoulder_y=262),
    "jim": Avatar(mouth=Spot((241, 193), 27, 13), mouth_width=40, mouth_tilt=-10,
                  eyes=(Spot((215, 146), 15, 7), Spot((262, 141), 15, 7)),
                  neck=(250, 236), chin_y=230, shoulder_y=268),
    "creed": Avatar(mouth=Spot((258, 264), 38, 16), mouth_width=52,
                    eyes=(Spot((229, 192), 19, 8), Spot((297, 197), 19, 8)),
                    neck=(265, 308), chin_y=304, shoulder_y=345),
    "pam": Avatar(mouth=Spot((234, 194), 29, 13), mouth_width=40, mouth_tilt=-9,
                  eyes=(Spot((205, 147), 15, 8), Spot((252, 143), 15, 8)),
                  neck=(245, 238), chin_y=234, shoulder_y=274),
    "oscar": Avatar(mouth=Spot((260, 267), 33, 17), mouth_width=48,
                    eyes=(Spot((229, 190), 18, 9), Spot((296, 193), 18, 9)),
                    neck=(258, 316), chin_y=310, shoulder_y=350),
}


def avatar_path(key: str) -> str:
    return f"{AVATAR_DIR}/{key}.png"


def avatar_of(key: str) -> Optional[Avatar]:
    return AVATARS.get(key) if os.path.isfile(avatar_path(key)) else None
