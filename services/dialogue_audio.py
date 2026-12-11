"""
Timing data shared by the TTS stage and the renderer, plus a silent
"preview" track for iterating on visuals without running TTS.
"""

import os
from dataclasses import dataclass, field
from typing import List

import numpy as np
import soundfile as sf

from core.scene_plan import SILENT_BEAT_SECONDS, is_silent_beat
from services.word_aligner import WordTiming, display_words


@dataclass
class LineAudio:
    index: int
    speaker: str
    emotion: str
    text: str
    start: float          # seconds from the start of the reel
    end: float
    words: List[WordTiming] = field(default_factory=list)
    match_ratio: float = 0.0
    qa: dict = field(default_factory=dict)   # takes, words_per_second, junk_db (see qwen_tts_generator)


@dataclass
class DialogueAudio:
    path: str
    duration: float
    sample_rate: int
    lines: List[LineAudio]


def silent_preview(lines, output_path: str, words_per_second: float = 2.8,
                   pause: float = 0.25, lead_in: float = 0.15, tail: float = 0.6) -> DialogueAudio:
    """Estimate timings from word counts and write a silent track of that length."""
    t = lead_in
    out: List[LineAudio] = []
    for i, line in enumerate(lines):
        if i:
            t += pause
        start, words = t, []
        for w in display_words(line.text):
            d = max(0.18, len(w) * 0.06 + 0.12) * 2.8 / words_per_second
            words.append(WordTiming(w, t, t + d))
            t += d
        if is_silent_beat(line):
            t += SILENT_BEAT_SECONDS
        out.append(LineAudio(i, line.speaker, line.emotion, line.text, start, t, words, 1.0))
    duration = t + tail

    sr = 24000
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sf.write(output_path, np.zeros(int(sr * duration), dtype=np.float32), sr)
    return DialogueAudio(os.path.abspath(output_path), duration, sr, out)
