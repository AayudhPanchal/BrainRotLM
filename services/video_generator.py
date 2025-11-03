import os
import uuid
import subprocess
import torch
from typing import List, Dict, Any, Optional

from TTS.api import TTS

from config.settings import settings

class VideoGenerator():
    """
    The "BrainRot Specialist" service.
    
    This class is responsible for the complex task of turning a text string
    into a final MP4 video with AI voiceover and karaoke-style subtitles.
    """
    
    def __init__(self):
        """
        Initializes the VideoGenerator.
        
        This loads the heavy TTS model into memory once, so it's ready
        to process requests quickly.
        """
        self.temp_dir = "temp_files"
        os.makedirs(self.temp_dir, exist_ok=True)

        self.video_dir = settings.VIDEO_DIRECTORY
        self.voice_samples_dir = settings.VOICE_SAMPLES_DIRECTORY
        self.voice_originals_dir = settings.VOICE_ORIGINALS_DIRECTORY
        
        os.makedirs(self.voice_samples_dir, exist_ok=True)
        os.makedirs(self.voice_originals_dir, exist_ok=True)
        
        if not os.path.exists(self.video_dir):
            raise FileNotFoundError(
                f"Video directory not found: {self.video_dir}. "
                "Please create it and add your background videos."
            )
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Initializing TTS model on device: {self.device}")

        try:
            self.tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
            print("Initialized VideoGenerator with XTTS voice cloning model.")
        except Exception as e:
            print(f"Error initializing TTS model: {e}")
            self.tts_model = None
        
    def generate_reel(self, text: str, video_theme: Optional[str] = None, voice_profile: Optional[str] = None) -> str:
        """
        The main public method that orchestrates the entire video generation process.
        
        Args:
            text: The text content to convert into a video reel.
            video_theme: Theme for background video ("minecraft" or "surfers").
                        If None, uses DEFAULT_VIDEO_THEME from settings.
            voice_profile: Voice to use ("michael", "jim", "dwight", "pam", "creed")
                          If None, uses DEFAULT_VOICE from settings or generic voice.
            
        Returns:
            The file path to the generated MP4 video.
        """
        
        if self.tts_model is None:
            raise RuntimeError("TTS model is not initialized. Cannot generate video.")
        
        background_video_path = self._get_background_video(video_theme)
        voice_sample_path = self._get_voice_sample(voice_profile)
            
        job_id = str(uuid.uuid4())
        
        audio_path = os.path.join(self.temp_dir, f"{job_id}.wav")
        subtitle_path = os.path.join(self.temp_dir, f"{job_id}.ass")
        output_video_path = os.path.join(self.temp_dir, f"{job_id}.mp4")
        
        files_to_cleanup = [audio_path, subtitle_path]

        try:
            print(f"[{job_id}] Generating audio and timestamps...")
            alignments = self._generate_audio_and_timestamps(text, audio_path, voice_sample_path)
            
            print(f"[{job_id}] Creating subtitle file...")
            self._create_subtitle_file(text, alignments, subtitle_path)
            
            print(f"[{job_id}] Running FFMPEG to create final video...")
            self._burn_subtitles_to_video(audio_path, subtitle_path, output_video_path, background_video_path)
            
            print(f"[{job_id}] Video reel generated successfully: {output_video_path}")
            return output_video_path
            
        except Exception as e:
            print(f"Error during video generation for job {job_id}: {e}")
            raise
            
        finally:
            print(f"[{job_id}] Cleaning up temporary files...")
            self._cleanup_files(files_to_cleanup)
    
    def _get_background_video(self, theme: Optional[str] = None) -> str:
        """
        Gets the path to the background video for the specified theme.
        
        Args:
            theme: Video theme ("minecraft" or "surfers").
                   If None, uses DEFAULT_VIDEO_THEME from settings.
        
        Returns:
            Full path to the video file.
        """
        if theme is None:
            theme = settings.DEFAULT_VIDEO_THEME
        
        video_filename = f"{theme}.mp4"
        video_path = os.path.join(self.video_dir, video_filename)
        
        if not os.path.exists(video_path):
            raise FileNotFoundError(
                f"Background video not found: {video_path}. "
                f"Available themes: minecraft, surfers. "
                f"Please ensure the video file exists in {self.video_dir}"
            )
        
        print(f"Using background video: {video_path}")
        return video_path
    
    def _get_voice_sample(self, voice_profile: Optional[str] = None) -> Optional[str]:
        """
        Gets the path to the voice sample audio file for cloning.
        
        Args:
            voice_profile: Voice profile name ("michael", "jim", "dwight", "pam", "creed")
                          If None, uses DEFAULT_VOICE from settings or returns None for generic voice.
        
        Returns:
            Full path to the voice sample file, or None if no voice cloning desired.
        """
        if voice_profile is None:
            voice_profile = settings.DEFAULT_VOICE
        
        if voice_profile is None:
            print("Using generic TTS voice (no voice cloning)")
            return None
        
        voice_filename = f"{voice_profile}.wav"
        voice_path = os.path.join(self.voice_samples_dir, voice_filename)
        
        if not os.path.exists(voice_path):
            print(f"⚠️ Voice sample not found: {voice_path}")
            print(f"Available voices in {self.voice_samples_dir}:")
            if os.path.exists(self.voice_samples_dir):
                available = [f for f in os.listdir(self.voice_samples_dir) if f.endswith('.wav')]
                if available:
                    for voice in available:
                        print(f"  - {voice.replace('.wav', '')}")
                else:
                    print("  (none)")
            print("Falling back to generic voice.")
            return None
        
        print(f"🎤 Using voice clone: {voice_profile}")
        return voice_path
    
    def _generate_audio_and_timestamps(self, text: str, audio_path: str, voice_sample_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """Uses the TTS model to generate speech audio with optional voice cloning."""
        
        if voice_sample_path:
            print(f"Cloning voice from: {voice_sample_path}")
            self.tts_model.tts_to_file(
                text=text,
                file_path=audio_path,
                speaker_wav=voice_sample_path,
                language="en",
                split_sentences=True
            )
        else:
            self.tts_model.tts_to_file(
                text=text,
                file_path=audio_path,
                language="en",
                split_sentences=True
            )
        
        words = text.split()
        num_words = len(words)
        
        estimated_duration = num_words / 2.5
        time_per_word = estimated_duration / num_words if num_words > 0 else 0
        
        alignments = []
        for i, word in enumerate(words):
            alignments.append({
                'word': word,
                'start': i * time_per_word,
                'end': (i + 1) * time_per_word
            })
        
        return alignments
    
    def _create_subtitle_file(self, text: str, timestamps: List[Dict[str, Any]], subtitle_path: str):
        """Creates an ASS subtitle file with karaoke-style word highlighting."""
        words = text.split()
        
        header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment
Style: Default,Impact,72,&H00FFFF&,&HFFFFFF&,&H000000&,&H000000&,0,0,0,0,100,100,0,0,1,3,2,5
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        
        with open(subtitle_path, 'w', encoding='utf-8') as f:
            f.write(header.strip() + "\n")
            
            word_index = 0
            for i, word_info in enumerate(timestamps):
                current_words = word_info['word'].split()
                num_current_words = len(current_words)
                
                start_time_s = word_info['start']
                end_time_s = word_info['end']
                
                start_str = self._format_ass_time(start_time_s)
                end_str = self._format_ass_time(end_time_s)
                
                line_parts = []
                for j, w in enumerate(words):
                    if j >= word_index and j < word_index + num_current_words:
                        line_parts.append(f"{{\\c&H00FFFF&}}{w}{{\\c&HFFFFFF&}}")
                    else:
                        line_parts.append(w)
                
                line_text = " ".join(line_parts)
                f.write(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{line_text}\n")
                word_index += num_current_words
    
    def _burn_subtitles_to_video(self, audio_path: str, subtitle_path: str, output_path: str, background_video_path: str):
        """
        Uses FFMPEG to combine background video, audio, and subtitles into a final MP4.
        Upscales 640x360 video to 1080x1920 (9:16 ratio) for reels.
        """
        escaped_subtitle_path = subtitle_path.replace("\\", "/").replace(":", "\\:")
        
        command = [
            'ffmpeg',
            '-stream_loop', '-1', 
            '-i', background_video_path,
            '-i', audio_path,
            '-vf', f"scale=w=1080:h=1920:force_original_aspect_ratio=increase,crop=w=1080:h=1920,ass=filename='{escaped_subtitle_path}'",
            '-map', '0:v',
            '-map', '1:a',
            '-c:v', 'libx264',
            '-c:a', 'aac',
            '-b:a', '192k',
            '-shortest', 
            '-y',
            output_path
        ]
        
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            print("--- FFMPEG ERROR ---")
            print(e.stdout)
            print(e.stderr)
            raise RuntimeError(f"FFMPEG command failed: {e.stderr}")
    
    def _format_ass_time(self, seconds: float) -> str:
        """Formats a float timestamp into ASS subtitle time format (H:MM:SS.CS)."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        cs = int((seconds - int(seconds)) * 100)
        return f"{h}:{m:02}:{s:02}.{cs:02}"
    
    def _cleanup_files(self, file_paths: List[str]):
        """Cleans up temporary files after video generation."""
        for path in file_paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception as e:
                print(f"Warning: Could not clean up file {path}. Error: {e}")