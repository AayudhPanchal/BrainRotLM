"""
Disk cache for finished dialogue lines (audio + word timings + QA).

Voicing a line takes 10-60 s of GPU time, so re-rendering a script after
editing one line (or after a crash in a later stage) should only voice what
changed. The key covers everything that affects the result: the text, voice,
emotion, the reference clip, and PROCESSING_VERSION (bump it whenever the
TTS or clean-up chain changes so stale audio is never reused).
"""

import hashlib
import json
import logging
import os
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

from services.word_aligner import WordTiming

log = logging.getLogger(__name__)

PROCESSING_VERSION = "2026-12-01.3"   # bump when TTS or clean-up changes


class LineCache:

    def __init__(self, directory: str, enabled: bool = True):
        self.directory = directory
        self.enabled = enabled
        if enabled:
            os.makedirs(directory, exist_ok=True)

    @staticmethod
    def key(text: str, voice: str, emotion: str, reference_id: str) -> str:
        raw = json.dumps([PROCESSING_VERSION, text, voice, emotion, reference_id])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def _paths(self, key: str) -> Tuple[str, str]:
        return os.path.join(self.directory, f"{key}.wav"), os.path.join(self.directory, f"{key}.json")

    def get(self, key: str) -> Optional[Tuple[np.ndarray, int, List[WordTiming], dict]]:
        if not self.enabled:
            return None
        wav, meta = self._paths(key)
        if not (os.path.isfile(wav) and os.path.isfile(meta)):
            return None
        try:
            audio, sr = sf.read(wav, dtype="float32")
            with open(meta, encoding="utf-8") as f:
                data = json.load(f)
            words = [WordTiming(**w) for w in data["words"]]
            return audio, sr, words, data["qa"]
        except Exception as e:  # corrupt entry: regenerate rather than fail the reel
            log.warning(f"Ignoring unreadable cache entry {key}: {e}")
            return None

    def put(self, key: str, audio: np.ndarray, sr: int, words: List[WordTiming], qa: dict) -> None:
        if not self.enabled:
            return
        wav, meta = self._paths(key)
        sf.write(wav, audio, sr)
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"words": [w.__dict__ for w in words], "qa": qa}, f)
