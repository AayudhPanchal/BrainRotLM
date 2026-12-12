"""
The characters' own recordings, prepared as reference clips for cloning.

A character can speak in its original voice when public/media/voices/originals/<key>.wav exists.
services/voice_prep.py turns that recording into a few short, clean reference clips and writes
private_refs/<key>/manifest.json. Both folders are gitignored: the voice actors agreed to the use
of their voices in this project, not to publishing the recordings (docs/DECISIONS.md, D48).

    references  the best clips joined into ~25 s references, best first, each with its exact transcript;
                cloning tries them in turn
    clips       the 3-12 s pieces they are made of
    centroid    the average ECAPA embedding of the character's speech
    threshold   a cloned take must be at least this similar to the centroid; the 5th percentile of
                held-out real segments, each compared with the centroid of the others
"""

import hashlib
import json
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from config.settings import settings

MANIFEST_VERSION = 2


class MissingRecordings(RuntimeError):
    """A character has no usable recordings, and the voice source says to use only recordings."""


@dataclass(frozen=True)
class ReferenceClip:
    path: str
    text: str
    seconds: float
    sha256: str


@dataclass(frozen=True)
class VoiceManifest:
    voice: str
    clips: List[ReferenceClip]      # the references cloning tries, best first
    centroid: np.ndarray
    threshold: float
    speech_minutes: float

    @property
    def refs_hash(self) -> str:
        """Changes whenever a clip, or the acceptance threshold, changes (part of the voice cache key)."""
        raw = json.dumps([clip.sha256 for clip in self.clips] + [round(self.threshold, 4)])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def recording_path(voice: str) -> str:
    return os.path.join(settings.ORIGINALS_DIR, f"{voice}.wav")


def manifest_path(voice: str) -> str:
    return os.path.join(settings.PRIVATE_REFS_DIR, voice, "manifest.json")


def has_recording(voice: str) -> bool:
    return os.path.isfile(recording_path(voice))


def load_manifest(voice: str) -> Optional[VoiceManifest]:
    """The character's prepared references, or None if it has none (or too few usable clips)."""
    path = manifest_path(voice)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    folder = os.path.dirname(path)
    if data.get("version") != MANIFEST_VERSION:
        return None
    clips = [ReferenceClip(os.path.join(folder, clip["file"]), clip["text"], clip["seconds"], clip["sha256"])
             for clip in data["references"]]
    if not clips:
        return None
    return VoiceManifest(voice=voice, clips=clips, centroid=np.load(os.path.join(folder, data["centroid"])),
                         threshold=float(data["threshold"]), speech_minutes=float(data["speech_minutes"]))


def needing_preparation(voices: List[str]) -> List[str]:
    """Characters that have a recording but no current manifest yet."""
    return [voice for voice in voices if has_recording(voice) and load_manifest(voice) is None]
