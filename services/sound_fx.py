"""Procedurally generated sound effects (no asset files needed) + music lookup."""

import glob
import os
import random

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


def pop(out_dir: str, seconds: float = 0.09) -> str:
    """A soft cartoon 'pop' for a character stepping forward: a quick downward pitch
    sweep with a fast decay, round rather than clicky."""
    path = os.path.join(out_dir, f"pop_{seconds}.wav")
    if os.path.isfile(path):
        return path
    n = int(SR * seconds)
    t = np.arange(n) / SR
    pitch = 900 * np.exp(-t * 28) + 260                # Hz: drops from ~1160 to ~300
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    envelope = (1 - np.exp(-t * 900)) * np.exp(-t * 45)
    tone = np.sin(phase) * envelope
    tone /= np.max(np.abs(tone)) or 1.0
    os.makedirs(out_dir, exist_ok=True)
    sf.write(path, np.stack([tone, tone], axis=1).astype(np.float32) * 0.8, SR)
    return path


def boom(out_dir: str, seconds: float = 1.1) -> str:
    """A deep cinematic 'boom' for a shocking line: a sub-bass hit sliding down in pitch,
    with a short burst of low rumble on top."""
    path = os.path.join(out_dir, f"boom_{seconds}.wav")
    if os.path.isfile(path):
        return path
    n = int(SR * seconds)
    t = np.arange(n) / SR
    pitch = 38 + 70 * np.exp(-t * 9)                   # Hz: drops from ~110 to ~40
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    hit = np.sin(phase) + 0.3 * np.sin(2 * phase)
    rumble = np.convolve(np.random.default_rng(11).standard_normal(n), np.ones(60) / 60, mode="same")
    envelope = (1 - np.exp(-t * 400)) * np.exp(-t * 3.2)
    tone = (hit + 0.8 * rumble * np.exp(-t * 12)) * envelope
    tone /= np.max(np.abs(tone)) or 1.0
    os.makedirs(out_dir, exist_ok=True)
    sf.write(path, np.stack([tone, tone], axis=1).astype(np.float32) * 0.9, SR)
    return path


def pick_music(out_dir: str) -> str:
    """A random track from MUSIC_DIR if there is one, otherwise a composed beat (services/music.py)."""
    from services.music import background_track

    tracks = [p for ext in ("mp3", "wav", "m4a", "ogg") for p in glob.glob(os.path.join(style.MUSIC_DIR, f"*.{ext}"))]
    return random.choice(tracks) if tracks else background_track(out_dir)

