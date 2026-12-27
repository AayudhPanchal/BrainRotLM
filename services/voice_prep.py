"""
Turns a character's recording into reference clips for cloning (private_refs/<key>/manifest.json).

    recording -> mono 24 kHz -> demucs: keep the vocals, drop music and background
              -> Whisper: segments with their text; drop music, laughter and unsure segments
              -> ECAPA: keep the segments of the main voice, drop other speakers and overlaps
              -> join neighbouring segments into 3-12 s windows
              -> score each window: SNR (vocals against what demucs removed), Whisper confidence,
                 similarity to the character's average voice
              -> keep the best REFERENCE_CLIPS windows as clips, cut at their first and last word, with the
                 words Whisper heard (small model, word timings) as their exact transcript
              -> join the best clips into two ~25 s references (cloning copies more of a voice from a longer one)
              -> acceptance threshold: 5th percentile of each window's similarity to the average of the others

Clips come from the recording itself when it has little background (the voice survives untouched);
from demucs' vocals stem only when the background is loud.

Cached: a manifest whose recording and settings are unchanged is kept. Models take turns and are
released after use (demucs on the GPU, Whisper and ECAPA on the CPU).
"""

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

from config.voice_references import REFERENCE_SPANS, SPAN_END_SLACK
from services import audio_cleanup, memory_guard
from services.original_voices import MANIFEST_VERSION, manifest_path, recording_path
from services.speaker_check import SpeakerEncoder, centroid, similarity

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
WHISPER_RATE = 16000
MIN_SECONDS, MAX_SECONDS = 3.0, 12.0
MAX_GAP = 0.6               # seconds of silence two segments may have between them and still share a window
MIN_SEGMENT_SECONDS = 1.0   # shorter segments carry too little voice for a speaker embedding
REFERENCE_CLIPS = 5
MIN_REFERENCE_CLIPS = 3
REFERENCES = 2                  # what cloning tries in turn: clips joined up to REFERENCE_SECONDS each
REFERENCE_SECONDS = 25.0
REFERENCE_GAP = 0.35            # silence between the clips of a reference
CLEAN_RECORDING_SNR_DB = 15.0   # above this (median), clips are cut from the recording, not the vocals stem
WHISPER_MODEL = "small"         # base misheard reference words ("Should a burn..."), and cloning follows the text
EDGE_PAD = 0.12                 # seconds kept before the first word and after the last (never into a neighbour)
REFERENCE_LEVEL_DB = -26.0      # every clip and reference part is levelled to this speech RMS: the recordings peak
                                # ~24 dB above their speech, so -26 keeps every peak under -1 dBFS, unlimited
SAME_SPEAKER_DISTANCE = 0.65        # cosine distance at which two segments count as different voices
THRESHOLD_PERCENTILE = 5
SCORE_WEIGHTS = {"similarity": 0.4, "snr": 0.3, "confidence": 0.3}
_NOT_SPEECH = re.compile(r"♪|\[[^\]]*\]|\([^)]*\)|\b(?:ha){2,}\b|\bmusic\b|\blaugh", re.I)
SETTINGS_ID = json.dumps([MANIFEST_VERSION, MIN_SECONDS, MAX_SECONDS, MAX_GAP, REFERENCE_CLIPS, REFERENCES,
                          REFERENCE_SECONDS, CLEAN_RECORDING_SNR_DB, WHISPER_MODEL, EDGE_PAD,
                          SAME_SPEAKER_DISTANCE, THRESHOLD_PERCENTILE, SCORE_WEIGHTS, REFERENCE_SPANS, SPAN_END_SLACK, REFERENCE_LEVEL_DB])


@dataclass
class Segment:
    start: float
    end: float
    text: str
    confidence: float           # exp(Whisper's average log-probability)
    embedding: Optional[np.ndarray] = None
    words: List[Tuple[float, float, str]] = field(default_factory=list)     # (start, end, word)

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Window:
    segments: List[Segment]
    embedding: Optional[np.ndarray] = None
    snr_db: float = 0.0
    similarity: float = 0.0
    score: float = 0.0

    @property
    def start(self) -> float:
        return self.segments[0].start

    @property
    def end(self) -> float:
        return self.segments[-1].end

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)

    @property
    def confidence(self) -> float:
        return float(np.mean([segment.confidence for segment in self.segments]))


def prepare(voice: str) -> Optional[str]:
    """Prepare `voice`'s recording; returns the manifest path, or None if too few usable clips were found."""
    source = recording_path(voice)
    out_path = manifest_path(voice)
    digest = _sha256(source)
    if _is_current(out_path, digest):
        log.info(f"Reference clips for {voice} are up to date")
        return out_path

    log.info(f"Preparing reference clips for {voice} from {source}")
    mix = _mono_24k(source)
    memory_guard.require_free_ram(f"vocal separation ({voice})")
    vocals = separate_vocals(mix)
    memory_guard.free_memory()

    memory_guard.require_free_ram(f"transcription ({voice})")
    segments, dropped, words = transcribe(vocals)
    encoder = SpeakerEncoder()
    for segment in segments:
        segment.embedding = encoder.embed(_cut(vocals, segment.start, segment.end), SAMPLE_RATE)
    spans = REFERENCE_SPANS.get(voice, [])
    voice_segments = main_voice(segments, spans)
    dropped["other_speakers"] = len(segments) - len(voice_segments)

    windows = join_into_windows(voice_segments)
    for window in windows:
        window.embedding = encoder.embed(_cut(vocals, window.start, window.end), SAMPLE_RATE)
        window.snr_db = _snr_db(_cut(vocals, window.start, window.end), _cut(mix, window.start, window.end))
    if len(windows) < MIN_REFERENCE_CLIPS + 1:
        log.warning(f"{voice}: only {len(windows)} usable 3-12 s windows; no voice check can be calibrated")
        return None

    threshold, held_out = calibrate_threshold([w.embedding for w in windows])
    average = centroid(w.embedding for w in windows)
    for window in windows:
        window.similarity = similarity(window.embedding, average)
    chosen = best_windows(windows, REFERENCE_CLIPS)
    clean = float(np.median([w.snr_db for w in windows])) >= CLEAN_RECORDING_SNR_DB
    chosen_spans = [span_reference(words, span) for span in spans]
    _write(voice, out_path, digest, mix if clean else vocals, chosen, average, threshold, held_out, chosen_spans,
           clip_audio="recording" if clean else "vocals stem", reference_spans=[list(span) for span in spans],
           speech_minutes=sum(s.seconds for s in voice_segments) / 60, source_minutes=len(mix) / SAMPLE_RATE / 60,
           dropped=dropped, windows=len(windows))
    memory_guard.free_memory()
    return out_path


def character_segments(voice: str) -> List[Segment]:
    """What the character itself says in its recording, as Whisper segments in order: the same cleaning
    as prepare (vocals only, music and unsure segments dropped, other speakers dropped), without the clips."""
    vocals = separate_vocals(_mono_24k(recording_path(voice)))
    memory_guard.free_memory()
    segments, _, _ = transcribe(vocals)
    encoder = SpeakerEncoder()
    for segment in segments:
        segment.embedding = encoder.embed(_cut(vocals, segment.start, segment.end), SAMPLE_RATE)
    return main_voice(segments, REFERENCE_SPANS.get(voice, []))


# --- stages ---------------------------------------------------------------------------

def separate_vocals(mix: np.ndarray) -> np.ndarray:
    """The vocals stem of `mix` (24 kHz mono), from demucs htdemucs; music and background are removed."""
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model_rate, vocals_index = model.samplerate, model.sources.index("vocals")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stereo = torchaudio.functional.resample(torch.from_numpy(mix)[None], SAMPLE_RATE, model_rate).repeat(2, 1)[None]
    try:
        with torch.no_grad():
            stems = apply_model(model.to(device), stereo, device=device, split=True, overlap=0.1, progress=False)[0]
        vocals = stems[vocals_index].mean(dim=0, keepdim=True).cpu()
    finally:
        del model
        memory_guard.free_memory()
    return torchaudio.functional.resample(vocals, model_rate, SAMPLE_RATE)[0].numpy()


def transcribe(vocals: np.ndarray):
    """Whisper segments of the vocals, without music, laughter, unsure or very short ones; and what was dropped.
    Each segment runs from its first word to its last, and its text is exactly those words."""
    import torch
    import torchaudio
    from faster_whisper import WhisperModel

    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    audio16 = torchaudio.functional.resample(torch.from_numpy(vocals)[None], SAMPLE_RATE, WHISPER_RATE)[0].numpy()
    raw, _ = model.transcribe(audio16, language="en", condition_on_previous_text=False, word_timestamps=True)
    kept, dropped, every_word = [], {"music_or_laughter": 0, "unsure": 0, "too_short": 0}, []
    for s in raw:
        words = [w for w in (s.words or []) if w.word.strip()]
        text = "".join(w.word for w in words).strip()
        if text and not _NOT_SPEECH.search(text):
            every_word += [(w.start, w.end, w.word.strip()) for w in words]
        if not text or _NOT_SPEECH.search(text):
            dropped["music_or_laughter"] += 1
        elif s.no_speech_prob > 0.5 or s.avg_logprob < -1.0:
            dropped["unsure"] += 1
        elif words[-1].end - words[0].start < MIN_SEGMENT_SECONDS:
            dropped["too_short"] += 1
        else:
            kept.append(Segment(words[0].start, words[-1].end, text, float(np.exp(s.avg_logprob)),
                                words=[(w.start, w.end, w.word.strip()) for w in words]))
    del model
    return kept, dropped, every_word


def main_voice(segments: List[Segment], spans: List[Tuple[float, float]] = ()) -> List[Segment]:
    """The segments spoken by the character: the cluster of speaker embeddings that the owner's reference
    spans fall in, or without spans the voice heard most. Other characters answering, and segments where
    voices overlap, fall into other clusters."""
    if len(segments) < 2:
        return list(segments)
    from scipy.cluster.hierarchy import fcluster, linkage

    labels = fcluster(linkage(np.stack([s.embedding for s in segments]), method="average", metric="cosine"),
                      t=SAME_SPEAKER_DISTANCE, criterion="distance")
    in_span = [label for segment, label in zip(segments, labels)
               if any(segment.start < end and segment.end > start for start, end in spans)]
    character = np.bincount(in_span).argmax() if in_span else np.bincount(labels).argmax()
    return [segment for segment, label in zip(segments, labels) if label == character]


def span_reference(words: List[Tuple[float, float, str]], span: Tuple[float, float]):
    """(start, end, text) of the owner's span, moved to whole words: from the first word in it to the
    sentence end nearest its end (within SPAN_END_SLACK), or else the last word that fits."""
    start, end = span
    inside = [w for w in words if w[0] >= start - 0.05 and w[1] <= end + SPAN_END_SLACK]
    sentence_ends = [i for i, w in enumerate(inside) if w[2][-1:] in ".!?" and abs(w[1] - end) <= SPAN_END_SLACK]
    if sentence_ends:
        last = min(sentence_ends, key=lambda i: abs(inside[i][1] - end))
    else:
        last = max(i for i, w in enumerate(inside) if w[1] <= end + 0.5)
    chosen = inside[:last + 1]
    before = [w for w in words if w[1] <= chosen[0][0]]
    after = [w for w in words if w[0] >= chosen[-1][1]]
    cut_start = max(0.0, chosen[0][0] - EDGE_PAD, before[-1][1] + 0.02 if before else 0.0)
    cut_end = min(chosen[-1][1] + EDGE_PAD, after[0][0] - 0.02 if after else float("inf"))
    return cut_start, cut_end, " ".join(w[2] for w in chosen)


def join_into_windows(segments: List[Segment]) -> List[Window]:
    """Neighbouring segments (at most MAX_GAP apart) joined into windows of 3-12 s."""
    windows, current = [], []
    for segment in segments:
        fits = current and segment.start - current[-1].end <= MAX_GAP and segment.end - current[0].start <= MAX_SECONDS
        if current and not fits:
            windows.append(Window(current))
            current = []
        current.append(segment)
    if current:
        windows.append(Window(current))
    return [w for w in windows if MIN_SECONDS <= w.end - w.start <= MAX_SECONDS]


def calibrate_threshold(embeddings: List[np.ndarray]):
    """The 5th percentile of each held-out window's similarity to the average of all the others.
    A real recording of the character scores at least this 95% of the time."""
    held_out = [similarity(e, centroid(embeddings[:i] + embeddings[i + 1:])) for i, e in enumerate(embeddings)]
    return float(np.percentile(held_out, THRESHOLD_PERCENTILE)), held_out


def group_into_references(clips: List[Window], count: int = REFERENCES,
                          seconds: float = REFERENCE_SECONDS) -> List[List[Window]]:
    """The clips, best first, joined into `count` references of up to `seconds` each (at least one clip each)."""
    references, current, length = [], [], 0.0
    for clip in clips:
        clip_seconds = clip.end - clip.start
        if current and length + clip_seconds > seconds:
            references.append(current)
            if len(references) == count:
                return references
            current, length = [], 0.0
        current.append(clip)
        length += clip_seconds + REFERENCE_GAP
    if current and len(references) < count:
        references.append(current)
    return references


def best_windows(windows: List[Window], count: int) -> List[Window]:
    """The `count` windows with the best combined rank of similarity, SNR and Whisper confidence."""
    def ranks(values):
        order = np.argsort(np.argsort(values))
        return order / max(1, len(values) - 1)

    measures = {"similarity": ranks([w.similarity for w in windows]), "snr": ranks([w.snr_db for w in windows]),
                "confidence": ranks([w.confidence for w in windows])}
    for i, window in enumerate(windows):
        window.score = float(sum(SCORE_WEIGHTS[name] * values[i] for name, values in measures.items()))
    return sorted(windows, key=lambda w: w.score, reverse=True)[:count]


# --- helpers --------------------------------------------------------------------------

def _mono_24k(path: str) -> np.ndarray:
    import librosa

    audio, sr = sf.read(path, dtype="float32")
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    return librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE) if sr != SAMPLE_RATE else audio


def _cut(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    return audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]


def _snr_db(vocals: np.ndarray, mix: np.ndarray) -> float:
    """Speech against everything demucs took out of the same stretch of the recording."""
    rest = mix[:len(vocals)] - vocals[:len(mix)]
    return float(10 * np.log10((np.sum(vocals ** 2) + 1e-9) / (np.sum(rest ** 2) + 1e-9)))


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _is_current(path: str, digest: str) -> bool:
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("source_sha256") == digest and data.get("settings") == SETTINGS_ID


def _write(voice, out_path, digest, source, chosen, average, threshold, held_out, spans=(), **stats) -> None:
    """Clips, references and the manifest. `source` is what the clips are cut from (recording or vocals);
    `spans` [(start, end, text)], the owner's choice, are joined into the only reference when given."""
    folder = os.path.dirname(out_path)
    os.makedirs(folder, exist_ok=True)
    clips, pieces = [], {}
    for rank, window in enumerate(chosen, start=1):
        name = f"clip_{rank}.wav"
        pieces[id(window)] = audio_cleanup.level_speech(
            _cut(source, max(0.0, window.start - EDGE_PAD), window.end + EDGE_PAD), SAMPLE_RATE, REFERENCE_LEVEL_DB)
        sf.write(os.path.join(folder, name), audio_cleanup.clean_reference(pieces[id(window)], SAMPLE_RATE,
                                                                           denoise=False), SAMPLE_RATE)
        clips.append({"file": name, "text": window.text, "seconds": round(window.end - window.start, 2),
                      "start": round(window.start, 2), "snr_db": round(window.snr_db, 1),
                      "whisper_confidence": round(window.confidence, 3), "similarity": round(window.similarity, 3),
                      "score": round(window.score, 3), "sha256": _sha256(os.path.join(folder, name))})
    references = []
    gap = np.zeros(int(REFERENCE_GAP * SAMPLE_RATE), np.float32)
    if spans:
        parts = [audio_cleanup.level_speech(_cut(source, start, end), SAMPLE_RATE, REFERENCE_LEVEL_DB)
                 for start, end, _ in spans]          # each part levelled, so joined parts match too
        audio = np.concatenate([piece for part in parts for piece in (part, gap)][:-1])
        sf.write(os.path.join(folder, "reference_1.wav"), audio_cleanup.clean_reference(audio, SAMPLE_RATE,
                                                                                       denoise=False), SAMPLE_RATE)
        references.append({"file": "reference_1.wav", "text": " ".join(text for _, _, text in spans),
                           "seconds": round(len(audio) / SAMPLE_RATE, 2),
                           "spans": [[round(start, 2), round(end, 2)] for start, end, _ in spans],
                           "sha256": _sha256(os.path.join(folder, "reference_1.wav"))})
    for number, group in enumerate([] if spans else group_into_references(chosen), start=1):
        name = f"reference_{number}.wav"
        audio = np.concatenate([part for window in group for part in (pieces[id(window)], gap)][:-1])
        sf.write(os.path.join(folder, name), audio_cleanup.clean_reference(audio, SAMPLE_RATE, denoise=False),
                 SAMPLE_RATE)
        references.append({"file": name, "text": " ".join(window.text for window in group),
                           "seconds": round(len(audio) / SAMPLE_RATE, 2),
                           "clips": [chosen.index(window) + 1 for window in group],
                           "sha256": _sha256(os.path.join(folder, name))})
    np.save(os.path.join(folder, "centroid.npy"), average)
    manifest = {"version": MANIFEST_VERSION, "voice": voice, "source_sha256": digest, "settings": SETTINGS_ID,
                "sample_rate": SAMPLE_RATE, "references": references, "clips": clips, "centroid": "centroid.npy",
                "threshold": round(threshold, 4), "held_out_windows": len(held_out),
                "held_out_similarity": {"p5": round(threshold, 3), "mean": round(float(np.mean(held_out)), 3),
                                        "min": round(float(np.min(held_out)), 3)},
                "speech_minutes": round(stats.pop("speech_minutes"), 2),
                "source_minutes": round(stats.pop("source_minutes"), 2), **stats}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    log.info(f"{voice}: {len(references)} references from {len(clips)} clips ({manifest['clip_audio']}), "
             f"threshold {threshold:.3f} ({len(held_out)} held-out windows), "
             f"{manifest['speech_minutes']} min of the main voice")
