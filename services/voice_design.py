"""
Designed voices: a brand-new synthetic voice for each character, made from a text description.

Qwen3-TTS VoiceDesign turns a description ("a bright, nasal tenor, over-excited...")
plus a sample paragraph into speech. That clip becomes the character's reference
voice (public/media/voices/<key>.wav), which the cloning model then copies for every
line, so the character sounds the same in every reel.

Several takes are generated; the one Whisper understands best, at the most natural
pace, is kept. The model is unloaded afterwards so the cloning model has the GPU.
"""

import gc
import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

from config.characters import Character, character
from services import word_aligner

log = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
TAKES = 6                   # at most; designing stops at the first good one
GOOD_ENOUGH = 0.95
SEED = 1234


@dataclass
class DesignTake:
    audio: np.ndarray
    sample_rate: int
    words_heard: float
    pace: float
    wanted_pace: float = 2.7
    pitch_error: float = 0.0    # semitones outside the character's range

    @property
    def score(self) -> float:
        return self.words_heard - abs(self.pace - self.wanted_pace) * 0.1 - self.pitch_error * 0.1


def ensure_voices(keys: List[str]) -> None:
    """Create the reference clip of every listed character that has no voice yet."""
    missing = [character(key) for key in keys if not os.path.isfile(character(key).voice_path)]
    if not missing:
        return
    model = _load_model()
    try:
        for cast_member in missing:
            _design_voice(model, cast_member)
    finally:
        del model
        _free_gpu()


def _design_voice(model, cast_member: Character) -> None:
    if cast_member.voice.reference_wav:
        raise FileNotFoundError(f"{cast_member.name}'s reference recording {cast_member.voice_path} is missing.")
    log.info(f"Designing a voice for {cast_member.name} (up to {TAKES} takes)...")
    takes = []
    for attempt in range(TAKES):
        takes.append(_take(model, cast_member, attempt))
        if takes[-1].score >= GOOD_ENOUGH:
            break
    best = max(takes, key=lambda take: take.score)
    os.makedirs(os.path.dirname(cast_member.voice_path), exist_ok=True)
    sf.write(cast_member.voice_path, best.audio, best.sample_rate)
    log.info(f"{cast_member.name}'s voice saved to {cast_member.voice_path} "
             f"(heard {best.words_heard:.0%}, {best.pace:.1f} words/s)")


def _take(model, cast_member: Character, attempt: int) -> DesignTake:
    import torch

    torch.manual_seed(SEED + attempt)
    waves, sample_rate = model.generate_voice_design(
        text=cast_member.voice.sample_text, instruct=cast_member.voice.design, language="English")
    audio = np.asarray(waves[0], dtype=np.float32)
    heard = word_aligner.transcribe_words(audio, sample_rate)
    expected = cast_member.voice.sample_text.split()
    words_heard = min(1.0, len(heard) / max(1, len(expected)))
    pace = len(heard) / max(1e-3, len(audio) / sample_rate)
    pitch = median_pitch(audio, sample_rate)
    log.info(f"  take {attempt + 1}: heard {words_heard:.0%}, {pace:.1f} words/s, {pitch:.0f} Hz")
    return DesignTake(audio, sample_rate, words_heard, pace, wanted_pace=cast_member.voice.pace,
                      pitch_error=pitch_error(pitch, cast_member.voice.pitch_hz))


def median_pitch(audio: np.ndarray, sample_rate: int) -> float:
    """The voice's typical pitch in Hz; 0 if nothing is voiced."""
    import librosa

    pitches, voiced, _ = librosa.pyin(audio, fmin=60, fmax=400, sr=sample_rate)
    return float(np.median(pitches[voiced])) if voiced.any() else 0.0


def pitch_error(pitch: float, wanted: Optional[Tuple[float, float]]) -> float:
    """How many semitones `pitch` lies outside the wanted range (Hz)."""
    if wanted is None or pitch <= 0:
        return 0.0
    nearest = min(max(pitch, wanted[0]), wanted[1])
    return abs(12 * float(np.log2(pitch / nearest)))


def _load_model():
    import torch
    from qwen_tts import Qwen3TTSModel

    from services.qwen_tts_generator import _resolve_model_path

    return Qwen3TTSModel.from_pretrained(_resolve_model_path(MODEL_ID), device_map="cuda:0",
                                         dtype=torch.bfloat16, attn_implementation="sdpa")


def _free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
