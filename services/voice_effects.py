"""Effects applied to a finished line of speech."""

from typing import List, Tuple

import numpy as np

from services.word_aligner import WordTiming


def deepened(audio: np.ndarray, sample_rate: int, words: List[WordTiming],
             semitones: float) -> Tuple[np.ndarray, List[WordTiming]]:
    """The line played slower, like a tape: deeper, bigger and more ponderous, with its word times to match."""
    if not semitones:
        return audio, words
    import librosa

    stretch = 2 ** (semitones / 12)
    slowed = librosa.resample(audio, orig_sr=sample_rate, target_sr=round(sample_rate * stretch))
    return slowed.astype(np.float32), [WordTiming(w.word, w.start * stretch, w.end * stretch) for w in words]
