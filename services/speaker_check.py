"""
Who is speaking? ECAPA speaker embeddings (SpeechBrain, trained on VoxCeleb), on the CPU.

Used to pick reference clips from a character's recordings, to accept or reject a cloned take
(does it sound like the recordings?), and by benchmark.py to measure voice identity. It runs
on the CPU so it never competes with the voice models for the 6 GB of VRAM; one embedding of
a few seconds of speech takes well under a second.
"""

import os
from typing import Iterable

import numpy as np

from config.settings import settings

MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_RATE = 16000


class SpeakerEncoder:

    def __init__(self):
        self._model = None

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Unit-length speaker embedding of mono `audio`."""
        import torch
        import torchaudio

        wave = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None]
        if sample_rate != MODEL_RATE:
            wave = torchaudio.functional.resample(wave, sample_rate, MODEL_RATE)
        with torch.no_grad():
            vector = self.model.encode_batch(wave).squeeze().numpy()
        return vector / np.linalg.norm(vector)

    def embed_file(self, path: str) -> np.ndarray:
        import soundfile as sf

        audio, sample_rate = sf.read(path, dtype="float32")
        return self.embed(audio.mean(axis=1) if audio.ndim > 1 else audio, sample_rate)

    @property
    def model(self):
        if self._model is None:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            self._model = EncoderClassifier.from_hparams(
                source=MODEL_ID, savedir=os.path.join(settings.TEMP_DIR, "ecapa"),
                run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
        return self._model


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two speaker embeddings (1 = same voice; unrelated voices score near 0-0.3)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def centroid(embeddings: Iterable[np.ndarray]) -> np.ndarray:
    """The average voice of several embeddings, unit length."""
    mean = np.mean(np.stack(list(embeddings)), axis=0)
    return mean / np.linalg.norm(mean)
