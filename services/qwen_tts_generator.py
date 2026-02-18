import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from config.voice_data import ref_audio_base, ref_texts, voices
from config.settings import settings

class VoiceGenerator():
    
    """
    The concrete implementation of the Qwen TTS voice cloning class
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

    def generate_audio(self, text, voice):
        
        if voice not in self.voices.keys(): 
            raise KeyError("Selected voice is not supported.")
    
        wavs, sr = self.model.generate_voice_clone(
            text=text,
            language='English',
            ref_audio=ref_audio_base + voice + ".wav",
            ref_text=self.reference_texts[voice]
        )
        sf.write(f"temp_files/audio.wav", wavs[0], sr)
        
vg = VoiceGenerator()
vg.generate_audio('Tomorrow at lunch I can tell you what a great boss you turned out to be', 'jim')