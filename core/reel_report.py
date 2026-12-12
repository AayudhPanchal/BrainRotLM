"""
QA report written next to every reel (`<reel>.report.json`).

It records what was rendered and how good each part came out, so a reel can
be audited (or a regression spotted) without re-listening to it:

    stages    seconds spent writing, voicing, preparing visuals and rendering
    lines     per line: timing, takes needed, words heard, pace, junk level, passed_qa, mode
    visuals   what was shown when
    warnings  anything that fell short of the quality bar, including every voice fallback

Every voiced line either passed every check (Whisper heard the words, natural pace, clean pauses,
and for a recording the speaker check) on its character's reference, or is listed as a fallback:
the designed voice instead of the character's recordings, rescue mode (cloned from the speaker
embedding alone), or its best take shipped without passing every check.
"""

import json
import os
import time
from contextlib import contextmanager
from typing import Dict



# Lines worse than these are listed as warnings in the report.
WARN_WORDS_HEARD = 0.85
WARN_PACE = 4.0


class StageTimer:
    """`with timer("voice"): ...` records how long each stage took."""

    def __init__(self):
        self.seconds: Dict[str, float] = {}

    @contextmanager
    def __call__(self, stage: str):
        start = time.time()
        try:
            yield
        finally:
            self.seconds[stage] = round(time.time() - start, 1)


def build_report(script, audio, cues, stage_seconds: Dict[str, float], preview: bool) -> Dict:
    lines, warnings = [], []
    for line in audio.lines:
        qa = dict(getattr(line, "qa", {}) or {})
        entry = {
            "speaker": line.speaker, "emotion": line.emotion, "text": line.text,
            "start": round(line.start, 2), "end": round(line.end, 2),
            "words_heard": round(line.match_ratio, 2), **qa,
        }
        lines.append(entry)
        if not preview and line.match_ratio < WARN_WORDS_HEARD:
            warnings.append(f"Line {line.index + 1} ({line.speaker}): only {line.match_ratio:.0%} of words heard")
        if not preview and qa.get("words_per_second", 0) > WARN_PACE:
            warnings.append(f"Line {line.index + 1} ({line.speaker}): fast delivery, {qa['words_per_second']} words/s")
        fallback = voice_fallback(entry)       # the entry still has words_heard; qa no longer does
        if fallback:
            warnings.append(f"Line {line.index + 1} ({line.speaker}): voice fallback, {fallback}")

    visuals = [{"start": round(c.start, 2), "end": round(c.end, 2), "card": os.path.basename(c.path),
                "swipe": c.animate} for c in cues]
    longest = max((c.end - c.start for c in cues), default=audio.duration)
    if longest > 12:
        warnings.append(f"One visual stays on screen for {longest:.0f}s")

    heard = [l.match_ratio for l in audio.lines]
    voiced = [entry for entry in lines if "passed_qa" in entry]      # silent beats have no take
    return {
        "topic": script.topic,
        "title": script.title,
        "cast": script.cast,
        "preview": preview,
        "duration_seconds": round(audio.duration, 1),
        "stage_seconds": stage_seconds,
        "summary": {
            "lines": len(audio.lines),
            "visuals": len(cues),
            "avg_words_heard": round(sum(heard) / len(heard), 2) if heard else 0,
            "total_takes": sum(l.get("takes", 1) for l in lines),
            "voiced_lines": len(voiced),
            "passed_qa": sum(voice_fallback(entry) is None for entry in voiced),      # no fallback of any kind
            "voice_fallbacks": sum(voice_fallback(entry) is not None for entry in voiced),
            "lines_from_recordings": sum(entry.get("voice_source") == "original" for entry in voiced),
        },
        "warnings": warnings,
        "lines": lines,
        "visuals": visuals,
    }


def voice_fallback(qa: Dict):
    """How a voiced line fell short of the normal path (cloned from the requested source's reference,
    every check passed); None if it did not."""
    if "passed_qa" not in qa:
        return None
    if qa.get("requested_source") == "original" and qa.get("voice_source") == "designed":
        return f"designed voice instead of the recordings: {qa.get('fallback_reason')}"
    if qa.get("mode") == "rescue":
        return "rescue mode (cloned from the speaker embedding, not the reference clip)"
    if not qa["passed_qa"]:
        return (f"best of {qa.get('takes', 1)} takes shipped without passing every check "
                f"(heard {qa.get('words_heard', 0):.0%}, {qa.get('words_per_second', 0)} words/s, "
                f"junk {qa.get('junk_db', 0)} dB)")
    return None


def write_report(video_path: str, script, audio, cues, stage_seconds: Dict[str, float], preview: bool) -> str:
    report = build_report(script, audio, cues, stage_seconds, preview)
    path = os.path.splitext(video_path)[0] + ".report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=_plain)
    return path


def _plain(value):
    """JSON fallback for numpy scalars (np.bool_, np.float32, ...)."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
