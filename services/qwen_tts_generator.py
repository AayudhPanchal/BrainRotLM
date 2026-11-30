import os
import re
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from config.voice_data import ref_audio_base, ref_texts, voices
from config.settings import settings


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
                        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                        device_map="cuda:0",
                        dtype=torch.bfloat16,
                        attn_implementation="sdpa",
                    )
        print("Initialised VoiceGenerator (Qwen3-TTS) on cuda:0...")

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
            ref_audio=ref_audio_base + voice + ".wav",
            ref_text=self.reference_texts[voice],
            # --- TTS inference parameters (tuned for expressive, human-like output) ---
            temperature=0.95,         # High = maximum prosodic variation and energy
            top_k=80,                 # Wider pool = more diverse pitch/rhythm choices
            top_p=0.9,                # Tighter nucleus = commits harder to expressive choices
            repetition_penalty=1.02,  # Gentle — preserves natural speech rhythm patterns
            do_sample=True,           # Required for temperature/top_k to take effect
            max_new_tokens=2048,      # Safety cap to prevent infinite generation
        )
        audio_data = wavs[0]

        # --- Trim leading silence/noise ---
        # TTS models often produce 200-700ms of low-level noise before speech.
        # Detect speech onset and trim everything before it so Whisper aligns
        # from t=0 and subtitles don't appear before speech starts.
        try:
            import numpy as np
            abs_data = np.abs(audio_data.astype(np.float32))
            # Use a 10ms RMS window to find speech onset
            window_size = max(1, int(sr * 0.01))
            # Compute rolling RMS
            threshold = 0.02 * np.max(abs_data)  # 2% of peak as threshold
            onset_sample = 0
            for start in range(0, len(abs_data) - window_size, window_size):
                window = abs_data[start:start + window_size]
                rms = np.sqrt(np.mean(window ** 2))
                if rms > threshold:
                    # Back up slightly to avoid clipping the attack
                    onset_sample = max(0, start - int(sr * 0.02))  # 20ms before onset
                    break
            if onset_sample > int(sr * 0.05):  # Only trim if > 50ms of silence
                trimmed_ms = (onset_sample / sr) * 1000
                audio_data = audio_data[onset_sample:]
                print(f"  Trimmed {trimmed_ms:.0f}ms of leading silence")
        except Exception as e:
            print(f"  Warning: Could not trim leading silence ({e})")

        sf.write(output_path, audio_data, sr)
        print(f"Audio written to: {output_path}")
        
        return os.path.abspath(output_path)

