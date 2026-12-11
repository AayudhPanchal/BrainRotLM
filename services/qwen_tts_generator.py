"""
Voice cloning with Qwen3-TTS (Base model), for narration and dialogue.

Dialogue lines go through a small "studio" chain so the result sounds like a
clean, natural recording rather than raw model output:

    generate take -> trim -> clean (high-pass + noise reduction)
                  -> QA with Whisper (all words? natural pace? no junk sounds?)
                  -> retake if bad, keep the best take
                  -> soften pauses between words -> match loudness

Qwen3-TTS Base takes no style instructions, so emotion comes from the words
the LLM writes, small punctuation nudges, sampling temperature and pacing.
"""

import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from config.settings import settings
from config.characters import CHARACTERS, character
from services import audio_cleanup, word_aligner
from core.scene_plan import SILENT_BEAT_SECONDS, is_silent_beat
from services.dialogue_audio import DialogueAudio, LineAudio
from services.line_cache import LineCache
from services.voice_effects import deepened
from services.word_aligner import WordTiming

log = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
SAMPLE_RATE = 24000

# Sampling tiers: more randomness = more animated prosody. Lines that share a
# voice and tier are voiced together in one batch (~2.5x faster on GPU).
SAMPLING_TIERS = {            # temperature, top_p
    "calm":   (0.75, 0.88),
    "normal": (0.85, 0.90),
    "lively": (0.95, 0.95),
}
# emotion -> (sampling tier, pause before the line when the speaker changes, s)
EMOTION_PROFILES = {
    "neutral":   ("normal", 0.22),
    "excited":   ("lively", 0.12),
    "shocked":   ("lively", 0.08),
    "confused":  ("normal", 0.28),
    "annoyed":   ("lively", 0.15),
    "sarcastic": ("calm",   0.30),
    "proud":     ("normal", 0.20),
    "nervous":   ("lively", 0.32),
    "deadpan":   ("calm",   0.35),
}
BATCH_SIZE = 4              # lines voiced per GPU call (4 fits ~6 GB of VRAM)
SAME_SPEAKER_PAUSE = 0.38   # a breath between two sentences by the same person
_EXCLAIM = {"excited", "shocked", "annoyed", "proud"}

# Take QA thresholds
MIN_WORDS_HEARD = 0.85      # fraction of script words Whisper must hear
RATE_RANGE = (1.6, 5.0)     # raw words/s; natural_pace slows up to 22%, so 5.0 ends at <=3.9
# Takes spent on a line that is only too fast or slow. Retakes rarely fix pace (lively lines
# stayed at 5.2-7.1 words/s over 4 takes) and the clean-up slows rushed lines anyway.
MAX_PACE_ONLY_TAKES = 2
MAX_ARTIFACT_DB = -7.0      # loudest sound inside pauses vs speech (breaths ~-10, stray words ~0)
SPEECH_LEVEL_DB = -20.0     # every line is matched to this speech RMS
MAX_ATTEMPTS = 4
RESCUE_FROM_ROUND = 3        # later rounds use speaker-embedding cloning (see VoiceGenerator)
CATASTROPHIC_HEARD = 0.5     # a take this unintelligible switches its line to rescue mode at once
MIN_SHIPPABLE_HEARD = 0.5    # below this after every attempt, the reel is not rendered
REFERENCE_SECONDS = 30.0    # clone references are trimmed to ~this length (faster, same voice)
NATURAL_PACE = 2.7          # words/s the reference excerpt should have (clones copy its tempo)


def _speech_rate(words: List[WordTiming], duration: float) -> float:
    """Words per second over the spoken span (first word start to last word end), so
    lead-in and tail silence don't make a rushed take look calm."""
    span = words[-1].end - words[0].start if len(words) > 1 else duration
    return len(words) / max(span, 1e-3)


def _resolve_model_path(repo_id: str) -> str:
    """Prefer the local HF cache snapshot.

    Loading by repo id makes transformers hit the Hub API (and fail on an
    expired token or no network) even when every file is already cached.
    """
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id, local_files_only=True)
    except Exception:
        return repo_id


@dataclass
class Take:
    audio: np.ndarray
    words: List[WordTiming]
    words_heard: float
    rate: float
    artifact_db: float

    @property
    def heard_enough(self) -> bool:
        # Short lines may miss up to 2 words: Whisper often mishears acronyms ("RAG", "LLM").
        n = max(1, len(self.words))
        return self.words_heard >= min(MIN_WORDS_HEARD, 1 - 2 / n)

    @property
    def pace_ok(self) -> bool:
        return RATE_RANGE[0] <= self.rate <= RATE_RANGE[1]

    @property
    def pauses_clean(self) -> bool:
        return self.artifact_db <= MAX_ARTIFACT_DB

    @property
    def ok(self) -> bool:
        return self.heard_enough and self.pace_ok and self.pauses_clean

    @property
    def only_misses_pace(self) -> bool:
        return self.heard_enough and self.pauses_clean

    @property
    def only_misses_words(self) -> bool:
        return self.pace_ok and self.pauses_clean

    @property
    def score(self) -> float:
        pace_penalty = 0.0 if self.pace_ok else 0.5
        artifact_penalty = max(0.0, self.artifact_db - MAX_ARTIFACT_DB) / 20
        return self.words_heard - pace_penalty - artifact_penalty

    def describe(self) -> str:
        return f"heard {self.words_heard:.0%}, {self.rate:.1f} words/s, junk {self.artifact_db:.0f} dB"


@dataclass
class _LineProgress:
    """A line being voiced: its best take so far, and whether it needs another."""
    best: Optional[Take] = None
    takes: int = 0
    rescue: bool = False
    last_heard: Optional[float] = None
    done: bool = False

    def add(self, take: Take, attempt: int) -> None:
        self.takes = attempt
        if self.best is None or take.score > self.best.score:
            self.best = take
        # Missing exactly as many words again, with clean pace and pauses, means Whisper
        # can't spell a term, not that the voice got it wrong: stop retaking.
        recogniser_limit = take.only_misses_words and self.last_heard == take.words_heard
        pace_is_all_that_is_left = self.best.only_misses_pace and attempt >= MAX_PACE_ONLY_TAKES
        self.last_heard = take.words_heard
        if take.words_heard < CATASTROPHIC_HEARD:
            self.rescue = True
        self.done = take.ok or recogniser_limit or pace_is_all_that_is_left


class VoicingError(RuntimeError):
    """A line could not be voiced intelligibly; rendering it would ship garbled audio."""


class VoiceGenerator:
    """Qwen3-TTS voice cloning of each character's reference voice (see config/characters.py)."""

    def __init__(self, use_cache: bool = True):
        self._model = None
        self._prompt_cache: Dict[str, list] = {}
        self.cache = LineCache(os.path.join(settings.TEMP_DIR, "line_cache"), enabled=use_cache)

    @property
    def model(self) -> Qwen3TTSModel:
        """Loaded on first use, so a fully cached re-render never touches the GPU."""
        if self._model is None:
            self._model = Qwen3TTSModel.from_pretrained(
                _resolve_model_path(MODEL_ID),
                device_map="cuda:0",
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            log.info("Loaded Qwen3-TTS on cuda:0")
        return self._model

    @staticmethod
    def _reference_id(voice: str) -> str:
        """Changes whenever the source clip or the excerpt-selection settings change."""
        stat = os.stat(character(voice).voice_path)
        return f"{voice}:{stat.st_size}:{int(stat.st_mtime)}:{REFERENCE_SECONDS}:{NATURAL_PACE}"

    # ------------------------------------------------------------------
    # Reference voices
    # ------------------------------------------------------------------

    def _prepare_reference(self, voice: str) -> Tuple[str, str]:
        """Clean, trimmed reference clip + its exact transcript (cached on disk).

        - Trimmed to ~REFERENCE_SECONDS at a sentence boundary: the model
          re-reads the whole reference for every take, so a 4-minute clip
          makes each line several times slower without improving the voice.
        - Denoised and padded with silence (see audio_cleanup.clean_reference).
        """
        out_dir = os.path.join(settings.TEMP_DIR, "voices_clean")
        wav_out = os.path.join(out_dir, f"{voice}.wav")
        txt_out = os.path.join(out_dir, f"{voice}.txt")
        src = character(voice).voice_path
        fresh = os.path.isfile(wav_out) and os.path.isfile(txt_out) and os.path.getmtime(wav_out) >= os.path.getmtime(src)
        if not fresh:
            os.makedirs(out_dir, exist_ok=True)
            audio, sr = sf.read(src, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio, text = self._trim_reference(audio, sr, character(voice).voice_transcript.strip())
            sf.write(wav_out, audio_cleanup.clean_reference(audio, sr), sr)
            with open(txt_out, "w", encoding="utf-8") as f:
                f.write(text)
            log.info(f"Reference for {voice}: {len(audio) / sr:.0f}s, {len(text.split())} words")
        with open(txt_out, encoding="utf-8") as f:
            return wav_out, f.read()

    @staticmethod
    def _trim_reference(audio: np.ndarray, sr: int, text: str) -> Tuple[np.ndarray, str]:
        """Pick the 18-32 s stretch of whole sentences whose pace is closest to natural speech.

        The clone copies the reference's tempo, so a rapid-fire excerpt makes
        every line sound rushed. Cuts only happen at sentence ends followed by
        a pause, so the transcript stays exact.
        """
        if len(audio) / sr <= REFERENCE_SECONDS + 5:
            return audio, text
        words, _ = word_aligner.align(text, word_aligner.transcribe_words(audio, sr), len(audio) / sr)

        # Indices where a clip may start: the first word, or right after a sentence end + pause.
        starts = [0] + [i + 1 for i in range(len(words) - 1)
                        if words[i].word[-1:] in ".!?" and words[i + 1].start - words[i].end >= 0.2]
        ends = [i - 1 for i in starts[1:]] + [len(words) - 1]   # sentence ends before those starts

        best = None
        for a in starts:
            for b in ends:
                seconds = words[b].end - words[a].start
                if b <= a or not 18 <= seconds <= REFERENCE_SECONDS + 2:
                    continue
                pace_error = abs((b - a + 1) / seconds - NATURAL_PACE)
                if best is None or pace_error < best[0]:
                    best = (pace_error, a, b)
        if best is None:
            return audio, text

        _, a, b = best
        # Cut in the middle of the surrounding pauses: Whisper's word edges are early,
        # and a reference that ends mid-word makes every clone start with that fragment.
        total = len(audio) / sr
        t0 = (words[a - 1].end + words[a].start) / 2 if a > 0 else max(0.0, words[a].start - 0.1)
        t1 = (words[b].end + words[b + 1].start) / 2 if b + 1 < len(words) else total
        return audio[int(t0 * sr): int(t1 * sr)], " ".join(w.word for w in words[a: b + 1])

    def _voice_prompt(self, voice: str, rescue: bool = False):
        """Clone prompt for a voice (cached; reference encoding is expensive).

        Default ("in-context") cloning continues from the reference audio + its
        transcript: the most character-faithful delivery, but when the transcript
        doesn't match a mumbled reference well it can fall into loops that
        repeat reference words. Rescue mode clones from the speaker embedding only:
        slightly less character-specific prosody, but it can't loop on the reference.
        """
        key = (voice, rescue)
        if key not in self._prompt_cache:
            ref_audio, ref_text = self._prepare_reference(voice)
            if rescue:
                self._prompt_cache[key] = self.model.create_voice_clone_prompt(
                    ref_audio=ref_audio, x_vector_only_mode=True)
            else:
                self._prompt_cache[key] = self.model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
        return self._prompt_cache[key]

    def _check_voice(self, voice: str) -> None:
        if voice not in CHARACTERS:
            raise KeyError(f"Voice {voice!r} not supported. Available: {', '.join(CHARACTERS)}")

    # ------------------------------------------------------------------
    # Text shaping
    # ------------------------------------------------------------------

    @staticmethod
    def _trim_silence(audio, sr, lead_pad=0.02, tail_pad=0.08):
        """Trim low-level noise before speech onset and after it ends."""
        data = np.asarray(audio, dtype=np.float32)
        win = max(1, int(sr * 0.01))
        n = len(data) // win
        if n < 3:
            return data
        rms = np.sqrt(np.mean(data[: n * win].reshape(n, win) ** 2, axis=1))
        voiced = np.nonzero(rms > 0.02 * float(np.max(np.abs(data))))[0]
        if voiced.size == 0:
            return data
        start = max(0, voiced[0] * win - int(sr * lead_pad))
        end = min(len(data), (voiced[-1] + 1) * win + int(sr * tail_pad))
        return data[start:end]

    @staticmethod
    def _format_for_expression(text: str) -> str:
        """Light punctuation clean-up that helps prosody without changing the words.

        - every sentence ends with . ! or ?
        - interjections that open a sentence get a comma ("Look, ...", "Okay, ...")
        - spaced hyphens become em-dashes (read as a dramatic pause)

        Must NOT change word count: the same text is used for subtitle alignment.
        """
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        result = " ".join(s if s[-1] in ".!?" else s + "." for s in sentences)

        interjections = ["look", "okay", "well", "listen", "hey", "alright", "honestly", "seriously", "wait"]
        for word in interjections:
            result = re.sub(rf"(^|(?<=[.!?]\s))({word})\s(?=\w)", r"\1\2, ", result, flags=re.IGNORECASE)

        return re.sub(r"\s+-\s+", " — ", result)

    @staticmethod
    def _shape_for_emotion(text: str, emotion: str) -> str:
        """Nudge final punctuation so the TTS hears the intended energy."""
        text = text.strip()
        if not text:
            return text
        if emotion in _EXCLAIM and text.endswith("."):
            return text[:-1] + "!"
        if emotion == "confused" and text[-1] not in ".!?":
            return text + "?"
        if emotion == "nervous" and text.endswith("."):
            return text[:-1] + "..."
        return text

    # ------------------------------------------------------------------
    # Dialogue
    # ------------------------------------------------------------------

    def _cache_key(self, line) -> str:
        return self.cache.key(line.text, line.speaker, line.emotion, self._reference_id(line.speaker))

    def _profile(self, emotion: str) -> Tuple[str, float]:
        return EMOTION_PROFILES.get(emotion, EMOTION_PROFILES["neutral"])

    def _record_takes(self, items: List[Tuple[str, str]], voice: str, tier: str,
                      rescue: bool = False) -> Tuple[List[Take], int]:
        """Voice several (text, spoken_text) items in one batch; QA each resulting take."""
        temperature, top_p = SAMPLING_TIERS[tier]
        longest = max(len(word_aligner.display_words(text)) for text, _ in items)
        wavs, sr = self.model.generate_voice_clone(
            text=[spoken for _, spoken in items],
            language="English",
            voice_clone_prompt=self._voice_prompt(voice, rescue) * len(items),
            temperature=temperature, top_k=80, top_p=top_p, repetition_penalty=1.05,
            do_sample=True,
            max_new_tokens=int(12 * (max(1, longest) / 1.4 + 2)),  # 12 codec frames/s, generous floor
        )
        return [self._qa_take(text, wav, sr) for (text, _), wav in zip(items, wavs)], sr

    def _qa_take(self, text: str, raw: np.ndarray, sr: int) -> Take:
        audio = self._trim_silence(raw, sr)
        audio = audio_cleanup.reduce_noise(audio_cleanup.high_pass(audio, sr), sr)
        duration = len(audio) / sr
        words, heard = word_aligner.best_alignment(text, audio, sr)
        return Take(
            audio=audio, words=words, words_heard=heard,
            rate=_speech_rate(words, duration),
            artifact_db=audio_cleanup.artifact_level(audio, sr, words),
        )

    def _finish(self, take: Take, sr: int, takes: int):
        """Post-process the chosen take; returns (audio, words, qa)."""
        audio = audio_cleanup.gate_pauses(take.audio, sr, take.words)
        audio, words = audio_cleanup.natural_pace(audio, sr, take.words)
        audio = audio_cleanup.match_loudness(audio, sr, words, SPEECH_LEVEL_DB)
        span = words[-1].end - words[0].start if len(words) > 1 else len(audio) / sr
        qa = {
            "words_heard": float(take.words_heard),
            "takes": int(takes),
            "passed_qa": bool(take.ok),
            "words_per_second": round(float(len(words) / max(span, 1e-3)), 2),
            "junk_db": round(float(take.artifact_db), 1),
        }
        return audio, words, qa

    def voice_lines(self, lines) -> Dict[int, Tuple[np.ndarray, int, List[WordTiming], dict]]:
        """Voice every line (index -> audio, sr, words, qa), reusing the cache.

        Uncached lines are grouped by (voice, sampling tier, mode) and voiced in
        batches; lines whose take fails QA are re-voiced together in the next
        round, up to MAX_ATTEMPTS takes each. A line switches to rescue mode
        (speaker-embedding cloning) after a catastrophic take or from round
        RESCUE_FROM_ROUND. The best take per line wins.

        Raises VoicingError if a line is still unintelligible after every attempt;
        such lines are never cached.
        """
        results, pending = self._cached_lines(lines)
        progress = {i: _LineProgress() for i in pending}
        sr = SAMPLE_RATE
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if not pending:
                break
            pending, sr = self._voice_round(lines, pending, progress, attempt)
        results.update(self._ship(lines, progress, sr))
        return results

    def _cached_lines(self, lines) -> Tuple[dict, List[int]]:
        """Lines whose take is cached, and the indices of those still to voice."""
        results, pending = {}, []
        for i, line in enumerate(lines):
            self._check_voice(line.speaker)
            if is_silent_beat(line):
                results[i] = (_silence(SILENT_BEAT_SECONDS, SAMPLE_RATE), SAMPLE_RATE, [], {"words_heard": 1.0})
                continue
            cached = self.cache.get(self._cache_key(line))
            if cached and cached[3].get("words_heard", 1.0) >= MIN_SHIPPABLE_HEARD:
                audio, sr, words, qa = cached
                results[i] = (audio, sr, words, dict(qa, cached=True))
            else:
                pending.append(i)
        if results:
            log.info(f"{len(results)}/{len(lines)} lines reused from cache")
        return results, pending

    def _voice_round(self, lines, pending: List[int], progress: Dict[int, _LineProgress],
                     attempt: int) -> Tuple[List[int], int]:
        """Voice every pending line once; return the lines that need another take."""
        if attempt >= RESCUE_FROM_ROUND:
            for i in pending:
                # Rescue mode trades some character fidelity for robustness, so it is only
                # for intelligibility problems (missing words / junk), never for pace alone.
                if not progress[i].best.only_misses_pace:
                    progress[i].rescue = True

        retakes, sr = [], SAMPLE_RATE
        for (voice, tier, rescue), batch in self._batches(lines, pending, progress):
            log.info(f"Voicing {len(batch)} {voice} line(s) [{tier}]"
                     + (" (rescue mode)" if rescue else "")
                     + (f", retake round {attempt}" if attempt > 1 else ""))
            items = [(lines[i].text, self._spoken_text(lines[i])) for i in batch]
            takes, sr = self._record_takes(items, voice, tier, rescue)
            for i, take in zip(batch, takes):
                progress[i].add(take, attempt)
                if not progress[i].done:
                    log.warning(f"  line {i + 1} needs a retake: {take.describe()}")
                    retakes.append(i)
        return retakes, sr

    def _batches(self, lines, pending: List[int], progress: Dict[int, _LineProgress]):
        """Yield ((voice, sampling tier, rescue mode), up to BATCH_SIZE line indices)."""
        groups: Dict[Tuple[str, str, bool], List[int]] = {}
        for i in pending:
            key = (lines[i].speaker, self._profile(lines[i].emotion)[0], progress[i].rescue)
            groups.setdefault(key, []).append(i)
        for key, members in groups.items():
            for start in range(0, len(members), BATCH_SIZE):
                yield key, members[start:start + BATCH_SIZE]

    def _spoken_text(self, line) -> str:
        return self._format_for_expression(self._shape_for_emotion(line.text, line.emotion))

    def _ship(self, lines, progress: Dict[int, _LineProgress], sr: int) -> dict:
        """Finish and cache every line's best take; refuse to ship unintelligible ones."""
        results, unusable = {}, []
        for i, line_progress in progress.items():
            take = line_progress.best
            if take.words_heard < MIN_SHIPPABLE_HEARD:
                unusable.append(f"line {i + 1} ({lines[i].speaker}): {lines[i].text!r} - {take.describe()}")
                continue
            audio, words, qa = self._finish(take, sr, line_progress.takes)
            qa["mode"] = "rescue" if line_progress.rescue else "clone"
            self.cache.put(self._cache_key(lines[i]), audio, sr, words, qa)
            results[i] = (audio, sr, words, qa)
        if unusable:
            raise VoicingError("Could not voice these lines intelligibly after every retake; rephrase them in "
                               "the script JSON and re-run with --script-file (other lines are cached):\n  "
                               + "\n  ".join(unusable))
        return results

    def generate_dialogue(self, lines, output_path=None, lead_in=0.15, tail=0.6) -> DialogueAudio:
        """Voice every line with its speaker's clone and stitch them into one track.

        lines: objects with .speaker, .emotion, .text (core.script_model.DialogueLine).
        Returns the WAV path with absolute per-line and per-word timings.
        """
        output_path = output_path or os.path.join(settings.TEMP_DIR, "dialogue.wav")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        lines = list(lines)
        voiced = self.voice_lines(lines)

        sr = SAMPLE_RATE
        track = [_silence(lead_in, sr)]
        timings: List[LineAudio] = []
        t = lead_in
        for i, line in enumerate(lines):
            audio, line_sr, words, qa = voiced[i]
            audio = _at_rate(audio, line_sr, sr)
            audio, words = deepened(audio, sr, words, character(line.speaker).voice.deepen_semitones)
            if i > 0:
                pause = self._pause_before(line, previous=lines[i - 1])
                track.append(_silence(pause, sr))
                t += pause
            duration = len(audio) / sr
            qa = dict(qa)
            timings.append(LineAudio(
                index=i, speaker=line.speaker, emotion=line.emotion, text=line.text,
                start=t, end=t + duration, match_ratio=qa.pop("words_heard", 0.0), qa=qa,
                words=[WordTiming(w.word, w.start + t, w.end + t) for w in words],
            ))
            track.append(audio)
            t += duration
        track.append(_silence(tail, sr))

        full = np.concatenate(track)
        sf.write(output_path, full, sr)
        duration = len(full) / sr
        average_heard = sum(line.match_ratio for line in timings) / max(1, len(timings))
        log.info(f"Dialogue audio: {duration:.1f}s, {len(timings)} lines, "
                 f"avg word match {average_heard:.0%} -> {output_path}")
        return DialogueAudio(os.path.abspath(output_path), duration, sr, timings)

    def _pause_before(self, line, previous) -> float:
        """A breath within one speaker's turn; a reaction gap (by emotion) between speakers."""
        if line.speaker == previous.speaker:
            return SAME_SPEAKER_PAUSE
        return self._profile(line.emotion)[1]


def _silence(seconds: float, sr: int) -> np.ndarray:
    return np.zeros(int(sr * seconds), dtype=np.float32)


def _at_rate(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Cached takes from an older model may use another sample rate."""
    if sr != target_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    return audio.astype(np.float32)
