"""
Word-level timing for subtitles.

Runs faster-whisper on a (short) audio clip and aligns its words to the
*script* words with a sequence matcher, so subtitles always show the script
text exactly as written while using real spoken timings. Words Whisper missed
or heard differently are interpolated between their matched neighbours, which
means one mis-heard word can never shift every subtitle after it.
"""

import logging
import difflib
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

try:
    from faster_whisper import WhisperModel as _WhisperModel
    _FASTER_WHISPER_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FASTER_WHISPER_AVAILABLE = False

_whisper_model = None


@dataclass
class WordTiming:
    word: str
    start: float
    end: float


def _get_whisper():
    global _whisper_model
    if _whisper_model is None and _FASTER_WHISPER_AVAILABLE:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute = "float16" if device == "cuda" else "int8"
        log.info(f"[Whisper] Loading 'base' on {device} ({compute}) for word alignment...")
        _whisper_model = _WhisperModel("base", device=device, compute_type=compute)
    return _whisper_model


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_words(n: int) -> str:
    """64 -> 'sixtyfour', 5000 -> 'fivethousand' (joined, to compare with normalised words)."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (_ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + "hundred" + (number_words(n % 100) if n % 100 else "")
    if n < 1_000_000:
        return number_words(n // 1000) + "thousand" + (number_words(n % 1000) if n % 1000 else "")
    return str(n)


def normalize(word: str) -> str:
    """Lowercase alphanumerics; whole numbers become words so '80' matches 'eighty'."""
    token = re.sub(r"[^a-z0-9]", "", word.lower())
    if token.isdigit() and len(token) <= 6:
        return number_words(int(token))
    return token


_SOUND_RULES = [("ph", "f"), ("ck", "k"), ("q", "k"), ("c", "k"), ("y", "i"), ("z", "s"),
                ("ee", "e"), ("ea", "e"), ("ie", "e"), ("oo", "u"), ("ou", "u")]


def sound_key(word: str) -> str:
    """Rough pronunciation key so homophones compare equal: 'syn'->'sin', 'beet'/'beat'->'bet'."""
    key = normalize(word)
    for a, b in _SOUND_RULES:
        key = key.replace(a, b)
    key = re.sub(r"(.)\1+", r"\1", key)            # collapse doubled letters
    return key[:-1] if len(key) > 3 and key.endswith("e") else key


SPAN_SIMILARITY = 0.8   # how alike a mis-transcribed span must sound to count as heard


def spans_sound_alike(script_words: List[str], heard_words: List[str]) -> bool:
    """True if two short word spans sound the same as a whole.

    Handles homophones ('SYN'/'sin', 'beet'/'beat') and vowel slips spread over
    several words ('Git may fast-forward' heard as 'get me fast -forward'), while
    single wrong words ('line'/'lane', 'stack'/'stick') stay different.
    """
    a = "".join(sound_key(w) for w in script_words)
    b = "".join(sound_key(w) for w in heard_words)
    if a == b:
        return True
    return min(len(a), len(b)) >= 8 and difflib.SequenceMatcher(None, a, b).ratio() >= SPAN_SIMILARITY


def glossary(text: str) -> str:
    """Jargon in a line (acronyms, terms with digits or hyphens, long words) to prime Whisper.

    Only these terms are passed, never the whole sentence, so Whisper can't simply
    'hear' words a garbled take never said.
    """
    terms = [w.strip(".,!?;:\"'()") for w in text.split()]
    keep = [t for t in terms if re.search(r"[A-Za-z0-9]", t) and (re.search(r"[A-Z]{2,}|\d|-", t) or len(t) >= 9)]
    return ", ".join(dict.fromkeys(keep))


def display_words(text: str) -> List[str]:
    """Script tokens that should appear as subtitle words (drops bare punctuation like '—')."""
    return [w for w in text.split() if normalize(w)]


def transcribe_words(audio: np.ndarray, sr: int, prompt: str = "") -> List[Tuple[float, float, str]]:
    """Whisper word timestamps for a mono float waveform. `prompt` primes rare vocabulary."""
    model = _get_whisper()
    if model is None:
        return []
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    segments, _ = model.transcribe(
        audio,
        language="en",
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        initial_prompt=prompt or None,
    )
    out = []
    for seg in segments:
        for w in seg.words or []:
            out.append((float(w.start), float(w.end), w.word.strip()))
    return out


def _spread(words: List[str], start: float, end: float) -> List[Tuple[float, float]]:
    """Distribute [start, end] across words proportionally to their length."""
    if not words:
        return []
    weights = [max(2, len(normalize(w))) for w in words]
    total = float(sum(weights))
    span = max(0.0, end - start)
    out, t = [], start
    for wgt in weights:
        d = span * wgt / total
        out.append((t, t + d))
        t += d
    return out


def align(
    text: str,
    whisper_words: List[Tuple[float, float, str]],
    duration: float,
) -> Tuple[List[WordTiming], float]:
    """Align script words to Whisper words.

    Returns:
        (timings, match_ratio) where match_ratio is the fraction of script
        words Whisper recognised exactly — a cheap TTS quality signal.
    """
    words = display_words(text)
    if not words:
        return [], 0.0
    if not whisper_words:
        spans = _spread(words, 0.0, duration)
        return [WordTiming(w, s, e) for w, (s, e) in zip(words, spans)], 0.0

    sn = [normalize(w) for w in words]
    wn = [normalize(w[2]) for w in whisper_words]
    times: List[Optional[Tuple[float, float]]] = [None] * len(words)
    exact = 0

    sm = difflib.SequenceMatcher(None, sn, wn, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                ws = whisper_words[j1 + k]
                times[i1 + k] = (ws[0], ws[1])
            exact += i2 - i1
        elif tag == "replace":
            # e.g. script "twenty-one" vs whisper "21": share the heard span.
            seg_start, seg_end = whisper_words[j1][0], whisper_words[j2 - 1][1]
            for k, span in enumerate(_spread(words[i1:i2], seg_start, seg_end)):
                times[i1 + k] = span
            # Same text with different tokenisation ("ultra-fast" vs "ultra" + "-fast"), or the
            # same sound with different spelling ("SYN" vs "sin"), was heard correctly.
            if "".join(sn[i1:i2]) == "".join(wn[j1:j2]) or spans_sound_alike(sn[i1:i2], wn[j1:j2]):
                exact += i2 - i1
            elif i2 - i1 == j2 - j1:
                exact += sum(spans_sound_alike([a], [b]) for a, b in zip(sn[i1:i2], wn[j1:j2]))

    # Interpolate any words Whisper skipped entirely.
    i = 0
    n = len(words)
    while i < n:
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 else 0.0
        right = times[j][0] if j < n else duration
        if right < left:
            right = left
        for k, span in enumerate(_spread(words[i:j], left, right)):
            times[i + k] = span
        i = j

    # Enforce monotonic, non-degenerate timings.
    result: List[WordTiming] = []
    prev_end = 0.0
    for w, (s, e) in zip(words, times):
        s = max(s, prev_end) if result else max(0.0, s)
        e = max(e, s + 0.06)
        e = min(e, max(duration, s + 0.06))
        result.append(WordTiming(w, s, e))
        prev_end = s  # allow touching, never reversing
    return result, exact / len(words)


def best_alignment(text: str, audio: np.ndarray, sr: int) -> Tuple[List[WordTiming], float]:
    """Align with a plain transcript and with a jargon-primed one; keep the better.

    Priming helps Whisper spell terms like 'SYN-ACK' or 'L1', but can also make it
    skip ordinary words, so neither transcript is trusted alone. A garbled take
    scores low either way: priming only covers the jargon.
    """
    duration = len(audio) / sr
    best = align(text, transcribe_words(audio, sr), duration)
    terms = glossary(text)
    if terms and best[1] < 1.0:
        primed = align(text, transcribe_words(audio, sr, terms), duration)
        if primed[1] > best[1]:
            best = primed
    return best
