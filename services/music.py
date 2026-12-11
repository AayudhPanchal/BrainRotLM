"""
Background music, composed on the spot: a light, bouncy lo-fi beat that sits under the voices.

Nothing is downloaded and nothing is licensed: the track is synthesised from a chord
progression, a bass line, a soft electric piano and a drum pattern. The renderer ducks it
under speech, so it only needs to fill the gaps and set the mood.

Tracks are cached by their recipe, so each MusicRecipe is composed once.
"""

import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 44100
A4 = 440.0


@dataclass(frozen=True)
class MusicRecipe:
    bpm: int = 96
    bars: int = 16                    # the renderer loops the track if the reel is longer
    swing: float = 0.12               # how late the off-beat hi-hats land, as a share of an 8th note
    chords: Tuple[Tuple[int, ...], ...] = (   # MIDI notes: Am9, Fmaj7, Cmaj7, G6
        (57, 60, 64, 67, 71), (53, 57, 60, 64), (48, 52, 55, 59), (43, 47, 50, 52, 55))
    seed: int = 3

    @property
    def beat_seconds(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_seconds(self) -> float:
        return 4 * self.beat_seconds

    @property
    def seconds(self) -> float:
        return self.bars * self.bar_seconds


DEFAULT_RECIPE = MusicRecipe()


def background_track(out_dir: str, recipe: MusicRecipe = DEFAULT_RECIPE) -> str:
    """Path to a stereo WAV of `recipe`, composing it the first time."""
    path = os.path.join(out_dir, f"music_{abs(hash(recipe)) % 10**8}.wav")
    if os.path.isfile(path):
        return path
    os.makedirs(out_dir, exist_ok=True)
    sf.write(path, compose(recipe), SR)
    return path


def compose(recipe: MusicRecipe) -> np.ndarray:
    """The whole track as a (samples, 2) float32 array, peaking at -3 dBFS."""
    rng = np.random.default_rng(recipe.seed)
    length = int(recipe.seconds * SR) + SR
    keys, bass, drums = np.zeros(length), np.zeros(length), np.zeros(length)

    for bar in range(recipe.bars):
        bar_start = bar * recipe.bar_seconds
        chord = recipe.chords[bar % len(recipe.chords)]
        _play_chord(keys, chord, bar_start, recipe)
        _play_bass(bass, chord[0] - 12, bar_start, recipe)
        if bar > 0:                      # the first bar is keys only: a soft way in
            _play_drums(drums, bar_start, recipe, rng)

    keys = _lowpass(keys, 2400)           # warm, lo-fi keys
    left = 0.55 * keys + 0.8 * bass + 0.75 * drums
    right = 0.55 * _delayed(keys, 0.012) + 0.8 * bass + 0.75 * drums
    stereo = np.stack([left, right], axis=1)[: int(recipe.seconds * SR)]
    stereo = _fade_edges(stereo, fade_seconds=0.02)   # loops without a click
    peak = float(np.max(np.abs(stereo))) or 1.0
    return (stereo / peak * 0.7).astype(np.float32)


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------

def _play_chord(track: np.ndarray, chord: Tuple[int, ...], bar_start: float, recipe: MusicRecipe) -> None:
    """Electric-piano stabs on beat one and the 'and' of beat two, slightly strummed."""
    for beat in (0.0, 1.5, 2.5):
        for order, note in enumerate(chord):
            start = bar_start + beat * recipe.beat_seconds + order * 0.012
            _add(track, start, _electric_piano(_frequency(note), 1.4 * recipe.beat_seconds) * 0.16)


def _play_bass(track: np.ndarray, root: int, bar_start: float, recipe: MusicRecipe) -> None:
    pattern: List[Tuple[float, int]] = [(0.0, root), (1.5, root), (2.0, root + 7), (3.0, root + 12)]
    for beat, note in pattern:
        _add(track, bar_start + beat * recipe.beat_seconds, _bass_note(_frequency(note), 0.9 * recipe.beat_seconds))


def _play_drums(track: np.ndarray, bar_start: float, recipe: MusicRecipe, rng: np.random.Generator) -> None:
    beat = recipe.beat_seconds
    for kick_beat in (0.0, 1.75, 2.5):
        _add(track, bar_start + kick_beat * beat, _kick())
    for snare_beat in (1.0, 3.0):
        _add(track, bar_start + snare_beat * beat, _snare(rng))
    for eighth in range(8):
        late = recipe.swing * beat / 2 if eighth % 2 else 0.0
        accent = 1.0 if eighth % 2 == 0 else 0.6
        _add(track, bar_start + eighth * beat / 2 + late, _hihat(rng) * accent)


def _electric_piano(frequency: float, seconds: float) -> np.ndarray:
    t = _time(seconds)
    tone = (np.sin(2 * np.pi * frequency * t)
            + 0.35 * np.sin(2 * np.pi * 2 * frequency * t) * np.exp(-t * 6)     # bell-like attack
            + 0.12 * np.sin(2 * np.pi * 3 * frequency * t) * np.exp(-t * 9))
    tremolo = 1 + 0.08 * np.sin(2 * np.pi * 5.0 * t)
    return tone * tremolo * _envelope(t, attack=0.006, decay=2.2)


def _bass_note(frequency: float, seconds: float) -> np.ndarray:
    t = _time(seconds)
    tone = np.sin(2 * np.pi * frequency * t) + 0.25 * np.sin(2 * np.pi * 2 * frequency * t)
    return 0.42 * tone * _envelope(t, attack=0.01, decay=3.0)


def _kick() -> np.ndarray:
    t = _time(0.35)
    pitch = 48 + 90 * np.exp(-t * 32)
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    return 0.9 * np.sin(phase) * _envelope(t, attack=0.002, decay=11)


def _snare(rng: np.random.Generator) -> np.ndarray:
    t = _time(0.22)
    noise = _highpass(rng.standard_normal(len(t)), 1200)
    body = np.sin(2 * np.pi * 190 * t)
    return (0.32 * noise + 0.25 * body) * _envelope(t, attack=0.001, decay=18)


def _hihat(rng: np.random.Generator) -> np.ndarray:
    t = _time(0.06)
    return 0.09 * _highpass(rng.standard_normal(len(t)), 7000) * _envelope(t, attack=0.0005, decay=60)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _frequency(midi_note: int) -> float:
    return A4 * 2 ** ((midi_note - 69) / 12)


def _time(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


def _envelope(t: np.ndarray, attack: float, decay: float) -> np.ndarray:
    """A fast linear rise over `attack` seconds, then an exponential decay at rate `decay`."""
    return np.minimum(1.0, t / attack) * np.exp(-t * decay)


def _add(track: np.ndarray, start_seconds: float, sound: np.ndarray) -> None:
    start = int(start_seconds * SR)
    end = min(len(track), start + len(sound))
    if start < end:
        track[start:end] += sound[: end - start]


def _lowpass(signal: np.ndarray, cutoff_hz: float) -> np.ndarray:
    return sosfilt(butter(2, cutoff_hz, btype="low", fs=SR, output="sos"), signal)


def _highpass(signal: np.ndarray, cutoff_hz: float) -> np.ndarray:
    return sosfilt(butter(2, cutoff_hz, btype="high", fs=SR, output="sos"), signal)


def _delayed(signal: np.ndarray, seconds: float) -> np.ndarray:
    shift = int(seconds * SR)
    return np.concatenate([np.zeros(shift), signal[:-shift]])


def _fade_edges(stereo: np.ndarray, fade_seconds: float) -> np.ndarray:
    n = int(fade_seconds * SR)
    ramp = np.linspace(0, 1, n)[:, None]
    stereo[:n] *= ramp
    stereo[-n:] *= ramp[::-1]
    return stereo
