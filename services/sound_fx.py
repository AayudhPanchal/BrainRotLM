"""Procedurally generated sound effects (no asset files needed) + music lookup."""

import glob
import os
import random
from typing import Optional

import numpy as np
import soundfile as sf

from config import reel_style as style

SR = 44100


def whoosh(out_dir: str, seconds: float = 0.30, brightness: float = 0.10, seed: int = 7) -> str:
    """A soft airy 'swipe' for when a new card slides in.

    Filtered noise whose low-pass cutoff rises and falls; `brightness` sets how
    high it opens (lower = darker, gentler). Cached by its parameters.
    """
    path = os.path.join(out_dir, f"whoosh_{seconds}_{brightness}_{seed}.wav")
    if os.path.isfile(path):
        return path
    rng = np.random.default_rng(seed)
    n = int(SR * seconds)
    t = np.linspace(0, 1, n, endpoint=False)
    noise = rng.standard_normal(n)

    cutoff = 0.01 + brightness * np.sin(np.pi * t) ** 2
    out = np.empty(n)
    acc = 0.0
    for i in range(n):  # one-pole low-pass with a moving cutoff
        acc += cutoff[i] * (noise[i] - acc)
        out[i] = acc
    out *= np.sin(np.pi * t) ** 2          # smooth fade in and out
    out /= np.max(np.abs(out)) or 1.0

    stereo = np.stack([out * (1 - 0.4 * t), out * (0.6 + 0.4 * t)], axis=1)  # slight left->right pan
    os.makedirs(out_dir, exist_ok=True)
    sf.write(path, (stereo * 0.8).astype(np.float32), SR)
    return path


def pick_music() -> Optional[str]:
    """Random track from MUSIC_DIR, or None if the folder is empty/missing."""
    tracks = [p for ext in ("mp3", "wav", "m4a", "ogg") for p in glob.glob(os.path.join(style.MUSIC_DIR, f"*.{ext}"))]
    return random.choice(tracks) if tracks else None
