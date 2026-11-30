import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from config.voice_data import ref_audio_base, ref_texts, voices
from config.settings import settings
from services import word_aligner
from services.word_aligner import WordTiming


# Qwen3-TTS Base (voice clone) has no instruction input, so emotion is shaped
# by (a) the words/punctuation the LLM writes, (b) sampling: more randomness
# = more animated prosody, (c) the pause before the line.
EMOTION_PROFILES = {
    #             temperature, top_p, pause_before(s)
    "neutral":   (0.80, 0.90, 0.22),
    "excited":   (1.00, 0.95, 0.12),
    "shocked":   (1.00, 0.95, 0.06),
    "confused":  (0.90, 0.92, 0.28),
    "annoyed":   (0.92, 0.92, 0.15),
    "sarcastic": (0.85, 0.90, 0.30),
    "proud":     (0.90, 0.92, 0.20),
    "nervous":   (0.95, 0.95, 0.32),
    "deadpan":   (0.65, 0.85, 0.35),
}
_EXCLAIM = {"excited", "shocked", "annoyed", "proud"}

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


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
class LineAudio:
    index: int
    speaker: str
    emotion: str
    text: str
    start: float
    end: float
    words: List[WordTiming] = field(default_factory=list)
    match_ratio: float = 0.0


@dataclass
class DialogueAudio:
    path: str
    duration: float
    sample_rate: int
    lines: List[LineAudio]


class VoiceGenerator():
    
    """
    The concrete implementation of the Qwen TTS voice cloning class.
    
    Uses the Qwen3-TTS-12Hz-1.7B-Base model for high-quality voice cloning
    from short reference audio samples.
    """
    
    def __init__(self):
        
        self.reference_texts = ref_texts
        self.voices = voices
        
        self.model = Qwen3TTSModel.from_pretrained(
                        _resolve_model_path(MODEL_ID),
                        device_map="cuda:0",
                        dtype=torch.bfloat16,
                        attn_implementation="sdpa",
                    )
        self._prompt_cache: Dict[str, list] = {}
        print("Initialised VoiceGenerator (Qwen3-TTS) on cuda:0...")

    def _voice_prompt(self, voice: str):
        """Reference-audio encoding is expensive; do it once per voice."""
        if voice not in self._prompt_cache:
            self._prompt_cache[voice] = self.model.create_voice_clone_prompt(
                ref_audio=ref_audio_base + voice + ".wav",
                ref_text=self.reference_texts[voice].strip(),
            )
        return self._prompt_cache[voice]

    @staticmethod
    def _trim_silence(audio, sr, lead_pad=0.02, tail_pad=0.08):
        """Trim low-level noise before speech onset and after it ends."""
        data = np.asarray(audio, dtype=np.float32)
        win = max(1, int(sr * 0.01))
        n = len(data) // win
        if n < 3:
            return data
        rms = np.sqrt(np.mean(data[: n * win].reshape(n, win) ** 2, axis=1))
        thresh = 0.02 * float(np.max(np.abs(data)))
        voiced = np.nonzero(rms > thresh)[0]
        if voiced.size == 0:
            return data
        start = max(0, voiced[0] * win - int(sr * lead_pad))
        end = min(len(data), (voiced[-1] + 1) * win + int(sr * tail_pad))
        return data[start:end]

    @staticmethod
    def _format_for_expression(text: str) -> str:
        """Format text to encourage more expressive, human-like TTS output.

        Qwen3-TTS derives prosody from punctuation and sentence structure.
        This method optimises the input by:
          - Ensuring every sentence ends with strong punctuation
          - Adding commas after common transitional words for natural pauses
          - Converting dashes to em-dashes for dramatic pacing cues

        IMPORTANT: This must NOT change word count or word boundaries.
        The same raw script text is used for Whisper alignment — if we add
        extra tokens here, the word counts diverge and subtitles drift.
        """
        # Ensure every sentence ends with punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        formatted = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if s[-1] not in '.!?':
                s += '.'
            formatted.append(s)

        result = ' '.join(formatted)

        # Add commas after common transitional words for natural pauses
        transitions = [
            'so', 'now', 'but', 'and', 'look', 'okay', 'right',
            'well', 'actually', 'basically', 'honestly', 'seriously',
            'listen', 'hey', 'alright', 'see', 'think',
        ]
        for word in transitions:
            # After sentence-ending punctuation
            result = re.sub(
                rf'(?<=[.!?]\s)({word})\s',
                rf'\1, ',
                result,
                flags=re.IGNORECASE,
            )
            # At the very start of the text
            result = re.sub(
                rf'^({word})\s',
                rf'\1, ',
                result,
                flags=re.IGNORECASE,
            )

        # Convert " - " to " — " for em-dash pacing (TTS treats these as pauses)
        result = re.sub(r'\s+-\s+', ' — ', result)

        return result

    def generate_audio(self, text, voice, output_path=None):
        """Generate voice-cloned audio from text using a character's voice.
        
        Args:
            text:        The narration text to synthesise.
            voice:       Character voice key (e.g. 'michael', 'dwight').
            output_path: Where to save the output WAV file.  Defaults to
                         ``<TEMP_DIR>/audio.wav`` from settings.
        
        Returns:
            str: Absolute path to the generated WAV file.
        
        Raises:
            KeyError: If the requested voice is not available.
        """
        if voice not in self.voices: 
            available = ", ".join(self.voices)
            raise KeyError(
                f"Selected voice '{voice}' is not supported. "
                f"Available: {available}"
            )
        
        if output_path is None:
            output_path = os.path.join(settings.TEMP_DIR, "audio.wav")
        
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # Format text for more expressive delivery
        expressive_text = self._format_for_expression(text)
    
        wavs, sr = self.model.generate_voice_clone(
            text=expressive_text,
            language='English',
            voice_clone_prompt=self._voice_prompt(voice),
            # --- TTS inference parameters (tuned for expressive, human-like output) ---
            temperature=0.95,         # High = maximum prosodic variation and energy
            top_k=80,                 # Wider pool = more diverse pitch/rhythm choices
            top_p=0.9,                # Tighter nucleus = commits harder to expressive choices
            repetition_penalty=1.02,  # Gentle — preserves natural speech rhythm patterns
            do_sample=True,           # Required for temperature/top_k to take effect
            max_new_tokens=2048,      # Safety cap to prevent infinite generation
        )
        audio_data = wavs[0]

        # Trim leading/trailing noise so Whisper aligns from t=0.
        audio_data = self._trim_silence(audio_data, sr)

        sf.write(output_path, audio_data, sr)
        print(f"Audio written to: {output_path}")
        
        return os.path.abspath(output_path)

    # ------------------------------------------------------------------
    # Dialogue (multi-speaker) generation
    # ------------------------------------------------------------------

    @staticmethod
    def _shape_for_emotion(text, emotion):
        """Nudge punctuation so the TTS hears the intended energy."""
        text = text.strip()
        if not text:
            return text
        if emotion in _EXCLAIM and text.endswith("."):
            text = text[:-1] + "!"
        elif emotion == "confused" and text[-1] not in ".!?":
            text += "?"
        elif emotion == "nervous" and text.endswith("."):
            text = text[:-1] + "..."
        return text

    def generate_line(self, text, voice, emotion="neutral", max_attempts=3):
        """Synthesise one dialogue line, retrying when the take is bad.

        A take is scored by how many script words Whisper hears back; takes
        with an implausible speaking rate (runaway babble or truncation) are
        rejected. Returns (audio, sr, word_timings, match_ratio) of the best take.
        """
        if voice not in self.voices:
            raise KeyError(f"Voice {voice!r} not supported. Available: {', '.join(self.voices)}")
        temperature, top_p, _ = EMOTION_PROFILES.get(emotion, EMOTION_PROFILES["neutral"])
        spoken = self._format_for_expression(self._shape_for_emotion(text, emotion))
        n_words = max(1, len(word_aligner.display_words(text)))
        max_tokens = int(12 * (n_words / 1.4 + 2))  # 12 codec frames/s, generous rate floor

        best = None
        for attempt in range(1, max_attempts + 1):
            wavs, sr = self.model.generate_voice_clone(
                text=spoken,
                language="English",
                voice_clone_prompt=self._voice_prompt(voice),
                temperature=temperature,
                top_k=80,
                top_p=top_p,
                repetition_penalty=1.05,
                do_sample=True,
                max_new_tokens=max_tokens,
            )
            audio = self._trim_silence(wavs[0], sr)
            dur = len(audio) / sr
            heard = word_aligner.transcribe_words(audio, sr)
            words, ratio = word_aligner.align(text, heard, dur)
            rate = n_words / max(dur, 1e-3)
            ok_rate = 1.0 <= rate <= 5.5
            score = ratio - (0.0 if ok_rate else 0.5)
            if best is None or score > best[0]:
                best = (score, audio, sr, words, ratio)
            if ratio >= 0.75 and ok_rate:
                break
            print(f"    retake {attempt}: heard {ratio:.0%} of words at {rate:.1f} words/s")
        _, audio, sr, words, ratio = best
        return audio, sr, words, ratio

    def generate_dialogue(self, lines, output_path=None, lead_in=0.15, tail=0.6):
        """Voice every line with its speaker's clone and stitch them together.

        Args:
            lines: iterable of objects with .speaker, .emotion, .text
                   (core.dialogue_writer.DialogueLine).
        Returns:
            DialogueAudio with the stitched WAV and absolute per-line/per-word timings.
        """
        if output_path is None:
            output_path = os.path.join(settings.TEMP_DIR, "dialogue.wav")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        chunks = []
        results = []
        sr_out = None
        t = lead_in
        lines = list(lines)
        for i, line in enumerate(lines):
            print(f"  [{i + 1}/{len(lines)}] {line.speaker} ({line.emotion}): {line.text[:60]}")
            audio, sr, words, ratio = self.generate_line(line.text, line.speaker, line.emotion)
            if sr_out is None:
                sr_out = sr
                chunks.append(np.zeros(int(sr * lead_in), dtype=np.float32))
            elif sr != sr_out:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=sr_out)
            if i > 0:
                pause = EMOTION_PROFILES.get(line.emotion, EMOTION_PROFILES["neutral"])[2]
                chunks.append(np.zeros(int(sr_out * pause), dtype=np.float32))
                t += pause
            dur = len(audio) / sr_out
            results.append(LineAudio(
                index=i, speaker=line.speaker, emotion=line.emotion, text=line.text,
                start=t, end=t + dur, match_ratio=ratio,
                words=[WordTiming(w.word, w.start + t, w.end + t) for w in words],
            ))
            chunks.append(audio.astype(np.float32))
            t += dur

        chunks.append(np.zeros(int(sr_out * tail), dtype=np.float32))
        full = np.concatenate(chunks)
        peak = float(np.max(np.abs(full))) or 1.0
        full = full * min(1.0, 0.95 / peak)
        sf.write(output_path, full, sr_out)
        duration = len(full) / sr_out
        avg = sum(r.match_ratio for r in results) / max(1, len(results))
        print(f"  Dialogue audio: {duration:.1f}s, {len(results)} lines, avg word match {avg:.0%} -> {output_path}")
        return DialogueAudio(os.path.abspath(output_path), duration, sr_out, results)
