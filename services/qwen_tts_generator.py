"""
Voice cloning with Qwen3-TTS (Base model), for narration and dialogue.

What a line is cloned from depends on the voice source (--voice-source):

    original   only the character's recordings, prepared as ~25 s references (services/voice_prep.py).
               A take is accepted only if Whisper hears the script AND its ECAPA similarity to the
               character's average voice is at least the threshold calibrated on held-out recordings.
               Up to TAKES_PER_CLIP takes from the best reference, then as many from the next; if none
               is accepted, the closest take Whisper understood is kept and the QA report says so.
               Sampling is calmer and the clean-up lighter, so less of the recorded voice is lost.
               A character without recordings stops the reel: it never gets a voice that isn't its own.
    designed   the voice designed from the character's description (services/voice_design.py).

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
from services.original_voices import MissingRecordings, VoiceManifest, load_manifest
from services.speaker_check import SpeakerEncoder, similarity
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
# Cloning a person's recording: a little calmer than designed voices keeps the takes close to the
# recorded voice; the owner approved the voices at 0.60-0.72 and asked for more expression, hence these.
ORIGINAL_SAMPLING_TIERS = {   # temperature, top_p
    "calm":   (0.68, 0.88),
    "normal": (0.76, 0.90),
    "lively": (0.86, 0.93),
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
TAKES_PER_CLIP = 4          # takes from one recording reference before the next one is tried
ORIGINAL_CLIPS_TRIED = 2    # the best reference, then the next; then the closest take is kept
NEAR_VOICE = 0.10           # a fallback take this close to the voice threshold still sounds like the character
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
@dataclass(frozen=True)
class Reference:
    """What a take is cloned from: one of the character's recording clips, or its designed voice."""
    source: str             # "original" or "designed"
    clip: int               # rank of the recording clip (1 = best); 0 for the designed voice
    wav: str
    text: str
    takes: int              # how many takes this reference gets


@dataclass
class _LineProgress:
    """A line being voiced: which reference it is on, its best take there, and whether it needs another."""
    references: List[Reference]
    stage: int = 0
    best: Optional[Take] = None
    best_similarity: Optional[float] = None
    best_reference: Optional[Reference] = None
    closest: Optional[Tuple[Take, float, Reference]] = None
    takes: int = 0          # all takes of the line, on every reference
    stage_takes: int = 0
    rescue: bool = False
    last_heard: Optional[float] = None
    done: bool = False
    fallback_reason: Optional[str] = None

    @property
    def reference(self) -> Reference:
        return self.references[self.stage]

    def add(self, take: Take, speaker_similarity: Optional[float] = None, threshold: Optional[float] = None) -> None:
        self.takes += 1
        self.stage_takes += 1
        if self.reference.source == "original":
            self._add_original(take, speaker_similarity, threshold)
        else:
            self._add_designed(take)

    def _add_original(self, take: Take, speaker_similarity: float, threshold: float) -> None:
        """Accepted only if Whisper heard the script and the voice is the character's; a take that
        only misses the pace is kept after MAX_PACE_ONLY_TAKES, as with designed voices. When every
        reference has had its takes, the closest take is kept (see `closest`)."""
        self._remember(take, speaker_similarity, threshold)
        sounds_right = speaker_similarity >= threshold
        if sounds_right and (self.best is None or take.score > self.best.score):
            self.best, self.best_similarity, self.best_reference = take, speaker_similarity, self.reference
        pace_is_all_that_is_left = (self.best is not None and self.best.only_misses_pace
                                    and self.stage_takes >= MAX_PACE_ONLY_TAKES)
        if (sounds_right and take.ok) or pace_is_all_that_is_left:
            self.done = True
        elif self.stage_takes >= self.reference.takes:
            drifted = self.closest[1] < threshold - NEAR_VOICE
            if self.stage + 1 < len(self.references):
                self.stage += 1
                self.best, self.best_similarity, self.stage_takes = None, None, 0
            elif drifted and not self.rescue:
                # Every take drifted into another voice (lines opening on "Wait, ...?" or "Oh ...?" do this);
                # cloning from the voiceprint alone holds the voice there (D66).
                self.rescue, self.best, self.best_similarity, self.stage_takes = True, None, None, 0
            else:
                self.best, self.best_similarity, self.best_reference = self.closest
                self.fallback_reason = (f"no take passed both Whisper and the voice check (threshold {threshold:.2f}); "
                                        f"kept the closest: {self.best.describe()}, voice {self.best_similarity:.2f}")
                self.done = True

    def _remember(self, take: Take, speaker_similarity: float, threshold: float) -> None:
        """The closest take so far: heard by Whisper first; then near the character's voice (within
        NEAR_VOICE of the threshold); then free of junk sounds in its pauses; then most like the recordings.
        A junk sound is heard by every viewer, but a clean take in someone else's voice is worse (D65)."""
        def rank(candidate: Take, voice_match: float):
            near = voice_match >= threshold - NEAR_VOICE
            return candidate.heard_enough, near, candidate.pauses_clean, voice_match, candidate.score
        if self.closest is None or rank(take, speaker_similarity) > rank(self.closest[0], self.closest[1]):
            self.closest = (take, speaker_similarity, self.reference)

    def _add_designed(self, take: Take) -> None:
        if self.best is None or take.score > self.best.score:
            self.best = take
        # Missing exactly as many words again, with clean pace and pauses, means Whisper
        # can't spell a term, not that the voice got it wrong: stop retaking.
        recogniser_limit = take.only_misses_words and self.last_heard == take.words_heard
        pace_is_all_that_is_left = self.best.only_misses_pace and self.stage_takes >= MAX_PACE_ONLY_TAKES
        self.last_heard = take.words_heard
        if take.words_heard < CATASTROPHIC_HEARD:
            self.rescue = True
        self.done = (take.ok or recogniser_limit or pace_is_all_that_is_left
                     or self.stage_takes >= self.reference.takes)


class VoicingError(RuntimeError):
    """A line could not be voiced intelligibly; rendering it would ship garbled audio."""



class VoiceGenerator:
    """Qwen3-TTS voice cloning of each character's reference voice (see config/characters.py)."""

    def __init__(self, use_cache: bool = True, voice_source: Optional[str] = None):
        self._model = None
        self._prompt_cache: Dict[tuple, list] = {}
        self.voice_source = voice_source or settings.VOICE_SOURCE
        self.speakers = SpeakerEncoder()        # CPU; loaded on the first take from a recording
        self._manifests: Dict[str, Optional[VoiceManifest]] = {}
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
    def _designed_reference_id(voice: str) -> str:
        """Changes whenever the designed clip or the excerpt-selection settings change."""
        stat = os.stat(character(voice).voice_path)
        return f"{voice}:{stat.st_size}:{int(stat.st_mtime)}:{REFERENCE_SECONDS}:{NATURAL_PACE}"

    def reference_id(self, voice: str) -> str:
        """The voice-cache key's reference part: the voice source and what the line may be cloned from.
        For recordings: the clips' and threshold's hash, the fallback rules, and the designed voice behind them."""
        manifest = self.manifest(voice)
        if manifest is None:
            return self._designed_reference_id(voice)
        return f"original:{voice}:{manifest.refs_hash}:{TAKES_PER_CLIP}x{ORIGINAL_CLIPS_TRIED}"

    def manifest(self, voice: str) -> Optional[VoiceManifest]:
        """The character's prepared recordings when the voice source is "original" (None otherwise)."""
        if self.voice_source != "original":
            return None
        if voice not in self._manifests:
            self._manifests[voice] = load_manifest(voice)
        return self._manifests[voice]

    def references(self, voice: str) -> List[Reference]:
        """What a line of `voice` is cloned from, in the order tried."""
        if self.voice_source == "designed":
            return [Reference("designed", 0, *self._prepare_reference(voice), takes=MAX_ATTEMPTS)]
        manifest = self.manifest(voice)
        if manifest is None:
            raise MissingRecordings(
                f"{voice} has no usable recording in {settings.ORIGINALS_DIR} (prepared into "
                f"{settings.PRIVATE_REFS_DIR}). Add {voice}.wav there, or use --voice-source designed.")
        return [Reference("original", rank, clip.path, clip.text, takes=TAKES_PER_CLIP)
                for rank, clip in enumerate(manifest.clips[:ORIGINAL_CLIPS_TRIED], start=1)]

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

    def _voice_prompt(self, voice: str, reference: Reference, rescue: bool = False):
        """Clone prompt for a voice (cached; reference encoding is expensive).

        Default ("in-context") cloning continues from the reference audio + its
        transcript: the most character-faithful delivery, but when the transcript
        doesn't match a mumbled reference well it can fall into loops that
        repeat reference words, and some lines pull it into another voice. Rescue mode
        clones from the speaker embedding only: slightly less character-specific prosody,
        but it can't loop on the reference and holds the voice on those lines.
        """
        key = (voice, reference.source, reference.clip, rescue)
        if key not in self._prompt_cache:
            ref_audio, ref_text = reference.wav, reference.text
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
        return self.cache.key(line.text, line.speaker, line.emotion, self.reference_id(line.speaker))

    def _profile(self, emotion: str) -> Tuple[str, float]:
        return EMOTION_PROFILES.get(emotion, EMOTION_PROFILES["neutral"])

    def _record_takes(self, items: List[Tuple[str, str]], voice: str, reference: Reference, tier: str,
                      rescue: bool = False) -> Tuple[List[Take], int]:
        """Voice several (text, spoken_text) items in one batch; QA each resulting take."""
        temperature, top_p = (ORIGINAL_SAMPLING_TIERS if reference.source == "original" else SAMPLING_TIERS)[tier]
        longest = max(len(word_aligner.display_words(text)) for text, _ in items)
        wavs, sr = self.model.generate_voice_clone(
            text=[spoken for _, spoken in items],
            language="English",
            voice_clone_prompt=self._voice_prompt(voice, reference, rescue) * len(items),
            temperature=temperature, top_k=80, top_p=top_p, repetition_penalty=1.05,
            do_sample=True,
            max_new_tokens=int(12 * (max(1, longest) / 1.4 + 2)),  # 12 codec frames/s, generous floor
        )
        light = reference.source == "original"
        return [self._qa_take(text, wav, sr, light) for (text, _), wav in zip(items, wavs)], sr

    def _qa_take(self, text: str, raw: np.ndarray, sr: int, light: bool = False) -> Take:
        """`light`: a clone of a recording keeps its texture (no noise reduction)."""
        audio = audio_cleanup.high_pass(self._trim_silence(raw, sr), sr)
        if not light:
            audio = audio_cleanup.reduce_noise(audio, sr)
        duration = len(audio) / sr
        words, heard = word_aligner.best_alignment(text, audio, sr)
        return Take(
            audio=audio, words=words, words_heard=heard,
            rate=_speech_rate(words, duration),
            artifact_db=audio_cleanup.artifact_level(audio, sr, words),
        )

    def _finish(self, take: Take, sr: int, takes: int, light: bool = False):
        """Post-process the chosen take; returns (audio, words, qa). `light`: a clone of a recording
        keeps its own tempo (no time-stretch)."""
        audio = audio_cleanup.gate_pauses(take.audio, sr, take.words)
        words = take.words
        if not light:
            audio, words = audio_cleanup.natural_pace(audio, sr, words)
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

        Uncached lines are grouped by (voice, reference, sampling tier, mode) and
        voiced in batches; lines whose take fails QA are re-voiced together in the
        next round. A line moves on to its next reference (next recording clip, then
        the designed voice) when the current one has had its takes. On the designed
        voice it switches to rescue mode (speaker-embedding cloning) after a
        catastrophic take or from its RESCUE_FROM_ROUND-th take.

        Raises VoicingError if a line is still unintelligible after every attempt;
        such lines are never cached.
        """
        results, pending = self._cached_lines(lines)
        progress = {i: _LineProgress(self.references(lines[i].speaker)) for i in pending}
        sr = SAMPLE_RATE
        rounds = TAKES_PER_CLIP * ORIGINAL_CLIPS_TRIED + MAX_ATTEMPTS
        for attempt in range(1, rounds + 1):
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
        for i in pending:
            line = progress[i]
            # Rescue mode trades some character fidelity for robustness, so it is only for
            # intelligibility problems (missing words / junk) on the designed voice, never for pace alone.
            if (line.reference.source == "designed" and line.stage_takes + 1 >= RESCUE_FROM_ROUND
                    and line.best is not None and not line.best.only_misses_pace):
                line.rescue = True

        retakes, sr = [], SAMPLE_RATE
        for (voice, reference, tier, rescue), batch in self._batches(lines, pending, progress):
            log.info(f"Voicing {len(batch)} {voice} line(s) [{tier}] from "
                     + (f"recording clip {reference.clip}" if reference.source == "original" else "the designed voice")
                     + (" (rescue mode)" if rescue else "")
                     + (f", round {attempt}" if attempt > 1 else ""))
            items = [(lines[i].text, self._spoken_text(lines[i])) for i in batch]
            takes, sr = self._record_takes(items, voice, reference, tier, rescue)
            manifest = self.manifest(voice)
            for i, take in zip(batch, takes):
                if reference.source == "original":
                    voice_match = similarity(self.speakers.embed(take.audio, sr), manifest.centroid)
                    progress[i].add(take, voice_match, manifest.threshold)
                else:
                    progress[i].add(take)
                if not progress[i].done:
                    log.warning(f"  line {i + 1} needs a retake: {take.describe()}"
                                + (f", voice match {voice_match:.2f} (needs {manifest.threshold:.2f})"
                                   if reference.source == "original" else ""))
                    retakes.append(i)
        return retakes, sr

    def _batches(self, lines, pending: List[int], progress: Dict[int, _LineProgress]):
        """Yield ((voice, reference, sampling tier, rescue mode), up to BATCH_SIZE line indices)."""
        groups: Dict[Tuple[str, Reference, str, bool], List[int]] = {}
        for i in pending:
            key = (lines[i].speaker, progress[i].reference, self._profile(lines[i].emotion)[0], progress[i].rescue)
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
            audio, words, qa = self._finish(take, sr, line_progress.takes,
                                            light=line_progress.reference.source == "original")
            qa.update(self._voice_record(lines[i].speaker, line_progress))
            self.cache.put(self._cache_key(lines[i]), audio, sr, words, qa)
            results[i] = (audio, sr, words, qa)
        if unusable:
            raise VoicingError("Could not voice these lines intelligibly after every retake; rephrase them in "
                               "the script JSON and re-run with --script-file (other lines are cached):\n  "
                               + "\n  ".join(unusable))
        return results

    def _voice_record(self, voice: str, line: _LineProgress) -> dict:
        """What the line was cloned from, for the QA report; a line kept below the voice threshold says so."""
        record = {"mode": "rescue" if line.rescue else "clone", "requested_source": self.voice_source,
                  "voice_source": line.reference.source}
        if line.reference.source == "original":
            record.update(ref_clip=line.best_reference.clip, speaker_similarity=round(float(line.best_similarity), 3),
                          similarity_threshold=round(self.manifest(voice).threshold, 3))
            if line.fallback_reason:
                record.update(below_voice_threshold=True, fallback_reason=line.fallback_reason)
        return record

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
            if qa.get("voice_source", "designed") == "designed":     # the pitch change is part of a designed voice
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
