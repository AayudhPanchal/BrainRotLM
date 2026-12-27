"""
How each character really talks: lines from its own recording, shown to the writer as examples (ablation A7).

    recording -> voice_prep.character_segments: the character's own speech, as Whisper segments in order
              -> private_refs/<key>/lines.json (gitignored, like the recording; made once)
    sample()  -> about SAMPLE_WORDS words of whole sentences, spread over the whole recording, so one
                 long story does not stand for the character

The writer is told never to reuse these lines, and the hard rules flag a line that does (copied_from_recording).
"""

import json
import logging
import os
import re
from functools import lru_cache
from typing import List

from config.settings import settings
from services.original_voices import has_recording

log = logging.getLogger(__name__)

SAMPLE_WORDS = 150
COPIED_WORDS = 6        # this many words in a row from the recording count as a copied line


def lines_path(voice: str) -> str:
    return os.path.join(settings.PRIVATE_REFS_DIR, voice, "lines.json")


def transcribe_lines(voice: str) -> List[str]:
    """The character's sentences from its recording; transcribed once, then read from lines.json."""
    path = lines_path(voice)
    if not os.path.isfile(path):
        from services.voice_prep import character_segments

        log.info(f"Transcribing {voice}'s recording for its voice sample")
        sentences = [s for segment in character_segments(voice) for s in _sentences(segment.text)]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sentences, f, indent=1, ensure_ascii=False)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def sample(voice: str) -> tuple:
    """About SAMPLE_WORDS words of the character's sentences, taken at even steps through the recording
    and kept in order; empty for a character without a recording or without lines.json yet."""
    if not os.path.isfile(lines_path(voice)):
        if has_recording(voice):
            log.warning(f"{voice} has a recording but no transcribed lines: run scripts/prepare_original_voices.py")
        return ()
    sentences = [s for s in transcribe_lines(voice) if len(s.split()) >= 3]
    if not sentences:
        return ()
    average = sum(len(s.split()) for s in sentences) / len(sentences)
    wanted = min(len(sentences), max(1, round(SAMPLE_WORDS / average)))
    step = len(sentences) / wanted
    return tuple(sentences[int(i * step)] for i in range(wanted))


def copied_from_recording(text: str, voice: str) -> bool:
    """Whether a line repeats COPIED_WORDS or more words in a row of what the character says in its recording."""
    spoken = _words(text)
    runs = {tuple(spoken[i:i + COPIED_WORDS]) for i in range(len(spoken) - COPIED_WORDS + 1)}
    if not runs or not os.path.isfile(lines_path(voice)):
        return False
    recorded = _words(" ".join(transcribe_lines(voice)))
    return any(tuple(recorded[i:i + COPIED_WORDS]) in runs for i in range(len(recorded) - COPIED_WORDS + 1))


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))
