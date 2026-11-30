import os
import wave
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
from moviepy.video.VideoClip import TextClip
from moviepy.video.tools.subtitles import SubtitlesClip
from moviepy.audio.io.AudioFileClip import AudioFileClip
import random
import math
import subprocess
from services.ffmpeg_utils import ffmpeg_exe
from services.dialogue_video import resolve_theme
try:
    from faster_whisper import WhisperModel as _WhisperModel
    _FASTER_WHISPER_AVAILABLE = True
except ImportError:
    _FASTER_WHISPER_AVAILABLE = False

# Shared Whisper model instance (lazy-loaded, avoids reloading per video)
_whisper_model_instance = None

def _get_whisper_model():
    """Lazy-load and cache the tiny Whisper model (CUDA if available)."""
    global _whisper_model_instance
    if _whisper_model_instance is None and _FASTER_WHISPER_AVAILABLE:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute = "float16" if device == "cuda" else "int8"
        print(f"  [Whisper] Loading tiny model on {device} ({compute}) for forced alignment...")
        _whisper_model_instance = _WhisperModel("tiny", device=device, compute_type=compute)
        print("  [Whisper] Model ready.")
    return _whisper_model_instance

# --- Output frame dimensions (9:16 portrait for reels) ---
FRAME_W = 1080
FRAME_H = 1920

# --- Avatar configuration ---
AVATAR_DIR = os.path.join('public', 'media', 'avatars')
AVATAR_MAP = {
    'michael': os.path.join(AVATAR_DIR, 'michael.png'),
    'jim': os.path.join(AVATAR_DIR, 'jim.png'),
    'dwight': os.path.join(AVATAR_DIR, 'dwight.png'),
    'creed': os.path.join(AVATAR_DIR, 'creed.png'),
}

class VideoGenerator():
    
    def __init__(self, video_type, audio_path, subtitle_text, voice=None):

        if video_type not in ['subway_surfers', 'minecraft']:
            raise ValueError("The video type is not supported.")
        self.audio_path = audio_path
        # duration in seconds (float)
        self.audio_duration = self._get_audio_length(audio_path)
        # integer clip length (seconds) used for cutting video
        self.video_length = int(math.ceil(self.audio_duration))
        self.subtitle_text = subtitle_text
        self.video_type = video_type
        # Cache for Whisper word timestamps — computed once, reused everywhere
        self._word_times_cache = None
        
        # Voice/avatar configuration
        self.voice = voice
        self.avatar_path = None
        if voice and voice in AVATAR_MAP:
            avatar_candidate = AVATAR_MAP[voice]
            if os.path.isfile(avatar_candidate):
                self.avatar_path = avatar_candidate
                print(f"Using avatar for '{voice}': {self.avatar_path}")
            else:
                print(f"Warning: Avatar file not found for '{voice}': {avatar_candidate}")
        
    def _get_audio_length(self, filename):
        """Returns the length of the wav file in seconds

        Args:
            filename (str): Path to the wav file

        Returns:
            _type_: _description_
        """
        with wave.open(filename, 'rb') as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            duration = frames / float(rate)
            print(f"Audio duration: {duration:.2f} seconds")
            return float(duration)
    
    def _get_video_clip(self):
        """Cuts a random clip, then crops and scales it to 9:16 portrait (1080x1920).

        The source gameplay footage is 16:9. We center-crop a vertical strip
        from it, then scale up to the target portrait resolution.
        """
        self.video_path = resolve_theme(self.video_type)
        video_type_duration = self._get_video_type_length(self.video_type)
        clip_length = self.video_length + 2  # small buffer
        max_start = max(0, int(video_type_duration - clip_length))
        start_time = random.randint(0, max_start) if max_start > 0 else 0
        end_time = start_time + clip_length
        print(f"{self.video_path}, {start_time}, {end_time}")

        input_abs = os.path.abspath(self.video_path).replace('\\', '/')
        out_name = f"{self.video_type}_video.mp4"
        out_abs = os.path.abspath(out_name).replace('\\', '/')

        # Use FFmpeg to: seek, crop center to 9:16, scale to 1080x1920
        # Source is 640x360. A 9:16 crop from 360px height:
        #   crop_w = 360 * 9/16 = 202.5 -> 202
        #   We crop 202x360 from center, then scale to 1080x1920
        cmd = [
            ffmpeg_exe(), "-y",
            "-ss", str(start_time),
            "-i", input_abs,
            "-t", str(clip_length),
            "-vf", f"crop=ih*9/16:ih,scale={FRAME_W}:{FRAME_H}:flags=lanczos",
            "-c:v", "libx264",
            "-preset", "fast",
            "-c:a", "aac",
            out_abs,
        ]
        print(f"Cutting and cropping clip to {FRAME_W}x{FRAME_H} portrait...")
        subprocess.run(cmd, check=True)
        return out_name
    
    def _get_video_type_length(self, video_type):
        """Gets the total length of the video type (minecraft or subway surfers)

        Args:
            video_type (_type_): Minecraft or Subway Surfers

        Returns:
            _type_: Duration of the video type from media/videos
        """
        with VideoFileClip(self.video_path) as vid:
            print(f"Video type: {video_type}, Duration: {vid.duration}")
            return float(vid.duration)
        
    def _get_word_timings_from_audio(self):
        """Use faster-whisper to get exact word-level timestamps from the audio.

        Result is cached on the instance — Whisper runs only once per video.
        Falls back to character-weighted estimation on failure.

        Returns:
            List of (start, end) float tuples aligned to self.subtitle_text words.
        """
        words = self.subtitle_text.split()
        if not words:
            return []

        # Return cached result if already computed
        if self._word_times_cache is not None:
            return self._word_times_cache

        if not _FASTER_WHISPER_AVAILABLE:
            print("  [Whisper] faster-whisper not available — using char-weighted fallback.")
            return self._char_weighted_times_fallback(words)

        try:
            model = _get_whisper_model()
            segments, _ = model.transcribe(
                self.audio_path,
                word_timestamps=True,
                language="en",
                vad_filter=True,
            )

            # Flatten all word-level results from whisper
            whisper_words = []
            for seg in segments:
                if seg.words:
                    for w in seg.words:
                        whisper_words.append((w.start, w.end, w.word.strip()))

            if not whisper_words:
                print("  [Whisper] No words detected — using char-weighted fallback.")
                return self._char_weighted_times_fallback(words)

            # Align whisper output to script words by sequence position.
            # Whisper may transcribe slightly differently, but the order and
            # count are almost always correct for clean TTS audio.
            times = []
            n_whisper = len(whisper_words)
            n_script = len(words)

            if n_whisper >= n_script:
                # More (or equal) whisper words — take first n_script
                for i in range(n_script):
                    times.append((whisper_words[i][0], whisper_words[i][1]))
            else:
                # Fewer whisper words — map proportionally
                ratio = n_whisper / n_script
                for i in range(n_script):
                    wi = min(int(i * ratio), n_whisper - 1)
                    wi_end = min(int((i + 1) * ratio), n_whisper - 1)
                    times.append((whisper_words[wi][0], whisper_words[wi_end][1]))

            print(f"  [Whisper] Aligned {n_script} script words to {n_whisper} whisper words.")
            self._word_times_cache = times
            return times

        except Exception as e:
            print(f"  [Whisper] Transcription failed ({e}) — using char-weighted fallback.")
            return self._char_weighted_times_fallback(words)

    def _char_weighted_times_fallback(self, words):
        """Character-count-weighted timing estimate used when Whisper is unavailable."""
        if not words or self.audio_duration <= 0:
            return []
        char_counts = [max(2, len(w)) for w in words]
        total_chars = sum(char_counts)
        times = []
        current = 0.0
        for cc in char_counts:
            dur = (cc / total_chars) * self.audio_duration
            times.append((current, current + dur))
            current += dur
        return times

    def _chunk_subtitle_text(self, max_words=7):
        """Splits subtitle_text into chunks using audio-aligned word timestamps.
        Returns list of dicts: {'start': float, 'end': float, 'text': str}
        """
        words = self.subtitle_text.split()
        if not words:
            return []
        word_times = self._get_word_timings_from_audio()
        chunks = []
        i = 0
        while i < len(words):
            j = min(i + max_words, len(words))
            chunks.append({
                'start': word_times[i][0],
                'end': word_times[j - 1][1],
                'text': " ".join(words[i:j]),
            })
            i = j
        return chunks

    def _get_word_timings(self):
        """Get individual word timings for karaoke effect using Whisper alignment.
        Returns list of dicts: {'start': float, 'end': float, 'word': str}
        """
        words = self.subtitle_text.split()
        if not words:
            return []
        word_times = self._get_word_timings_from_audio()
        return [
            {'start': word_times[i][0], 'end': word_times[i][1], 'word': word}
            for i, word in enumerate(words)
        ]

    def burn_subtitles(self, input_video_path, subtitle_path, output_path, font='Arial', fontsize=40, color='white', stroke_width=2, pos=('center', 'bottom')):
        """Burn subtitles (SRT or ASS) onto a video using ffmpeg.

        This uses ffmpeg's subtitles filter (for SRT) or ass filter (for ASS).
        Ensure `ffmpeg` is installed and on PATH.
        """
        input_abs = os.path.abspath(input_video_path).replace('\\', '/')
        sub_abs = os.path.abspath(subtitle_path).replace('\\', '/')
        output_abs = os.path.abspath(output_path).replace('\\', '/')

        # Detect format and use appropriate filter
        is_ass = subtitle_path.lower().endswith('.ass')
        
        sub_escaped = sub_abs.replace(":", "\\:")
        
        if is_ass:
            # ASS format: use 'ass' filter for better styling support
            vf = f"ass='{sub_escaped}'"
        else:
            # SRT format: use 'subtitles' filter
            vf = f"subtitles=filename='{sub_escaped}'"
        
        cmd = [
            ffmpeg_exe(), "-y",
            "-i", input_abs,
            "-vf", vf,
            "-c:v", "libx264",
            "-c:a", "copy",
            output_abs,
        ]

        subprocess.run(cmd, check=True)

    def _composite_images(self, input_video, output_path, image_cues=None):
        """Overlay timed content images (with bounce-in) and avatar onto the video.
        
        Layout for 1080x1920 (9:16) frame:
          - Content images: top-center, each shown only during its time window
                            with a bounce-in scale animation on entry
          - Avatar:         bottom-left corner, visible for the entire duration
          - Subtitles:      bottom-center (burned in previous step)
        
        Bounce animation: image scales from 0 -> 1.15 -> 1.0 over 0.4 seconds
        using FFmpeg overlay expressions.
        
        Args:
            input_video: Path to the video with burned subtitles
            output_path: Path for the output video with overlays
            image_cues:  List of ImageCue objects from ImageFetcher (timed images)
        """
        input_abs = os.path.abspath(input_video).replace('\\', '/')
        output_abs = os.path.abspath(output_path).replace('\\', '/')
        
        inputs = ["-i", input_abs]
        filter_parts = []
        overlay_chain = "[0:v]"
        input_idx = 1  # 0 is the base video

        # --- Timed content image overlays with bounce-in ---
        valid_cues = []
        if image_cues:
            valid_cues = [c for c in image_cues if c.processed_path and os.path.isfile(c.processed_path)]

        content_target_w = int(FRAME_W * 0.85)
        bounce_dur = 0.4  # seconds for the bounce-in animation

        for ci, cue in enumerate(valid_cues):
            img_abs = os.path.abspath(cue.processed_path).replace('\\', '/')
            inputs.extend(["-i", img_abs])

            # Scale to target width
            filter_parts.append(
                f"[{input_idx}:v]scale={content_target_w}:-1[cimg{ci}]"
            )

            # Bounce-in overlay expression:
            #   t_rel = (t - start_time)  -- time since this image appears
            #   bounce phase (0-0.4s):
            #     progress = t_rel / bounce_dur  (0 to 1)
            #     scale_factor = progress * (1 + 0.15*(1-progress))
            #     This overshoots to ~1.08 at progress=0.5, settles to 1.0
            #   We apply scale via the overlay position:
            #     center_x = (W - w*sf) / 2
            #     y = H*0.05 + (h - h*sf)/2  (keep centered vertically within its zone)
            #   After bounce (t_rel >= 0.4): static at final position
            #
            # FFmpeg expression variables:
            #   W,H = main video width,height
            #   w,h = overlay width,height
            #   t   = timestamp in seconds
            start = f"{cue.start_time:.3f}"
            end = f"{cue.end_time:.3f}"
            bd = f"{bounce_dur:.3f}"

            # Scale factor expression (bounce then static)
            # sf = if t_rel < bounce_dur: min(1, t_rel/bd) * (1 + 0.15*max(0, 1 - t_rel/bd))
            #      else: 1.0
            sf_expr = (
                f"if(lt(t-{start},{bd}),"
                f"min(1,(t-{start})/{bd})*(1+0.15*max(0,1-(t-{start})/{bd})),"
                f"1)"
            )

            # X position: center the scaled image
            # overlay_x = (W - w*sf) / 2  =>  (W - w*sf)/2  =>  W/2 - w*sf/2
            x_expr = f"(W-w*{sf_expr})/2"

            # Y position: 5% from top, centered during bounce
            y_expr = f"H*0.05+(h-h*{sf_expr})/2"

            # Enable only during this cue's time window
            enable_expr = f"between(t,{start},{end})"

            filter_parts.append(
                f"{overlay_chain}[cimg{ci}]overlay="
                f"x='{x_expr}':"
                f"y='{y_expr}':"
                f"enable='{enable_expr}':"
                f"format=auto[ovr{input_idx}]"
            )
            overlay_chain = f"[ovr{input_idx}]"
            input_idx += 1
        
        # --- Character avatar overlay (bottom-left, always visible) ---
        if self.avatar_path and os.path.isfile(self.avatar_path):
            avatar_abs = os.path.abspath(self.avatar_path).replace('\\', '/')
            inputs.extend(["-i", avatar_abs])
            
            avatar_target_w = int(FRAME_W * 0.50)
            scale_filter = f"[{input_idx}:v]scale={avatar_target_w}:-1[avatar_scaled]"
            filter_parts.append(scale_filter)
            filter_parts.append(
                f"{overlay_chain}[avatar_scaled]overlay=0:H-h:format=auto[ovr{input_idx}]"
            )
            overlay_chain = f"[ovr{input_idx}]"
            input_idx += 1
        
        if not filter_parts:
            print("No image overlays to apply, skipping compositing step.")
            import shutil
            shutil.copy2(input_video, output_path)
            return
        
        filter_complex = ";".join(filter_parts)
        
        cmd = [
            ffmpeg_exe(), "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", overlay_chain,
            "-map", "0:a?",
            "-c:v", "libx264",
            "-c:a", "copy",
            "-pix_fmt", "yuv420p",
            output_abs,
        ]
        
        print(f"Running FFmpeg overlay compositing...")
        print(f"  Timed images: {len(valid_cues)}")
        print(f"  Avatar: {self.avatar_path}")
        subprocess.run(cmd, check=True)
        print(f"Image overlay compositing complete: {output_abs}")

    def generate_video(self, output_path='final_video.mp4', max_words=3, cleanup=True, image_cues=None):
        """Full pipeline: cut video clip, generate karaoke subtitles, burn subtitles,
        overlay images with bounce animation, and attach audio.

        Args:
            output_path: Path for final video
            max_words: Maximum words per subtitle line
            cleanup: Remove intermediate files
            image_cues: Optional list of ImageCue objects from
                       ImageFetcher.get_timed_content_images(). Each cue has
                       start_time, end_time, and processed_path. If None/empty,
                       only the avatar overlay is applied.

        Returns path to final video file.
        """
        # 1) cut a video clip matching audio length, crop to 9:16 portrait
        clip_path = self._get_video_clip()

        # 2) generate karaoke-style ASS subtitles (sized for 1080x1920)
        sub_path = f"{self.video_type}_subs.ass"
        self.generate_ass_karaoke(sub_path, max_words=max_words)

        # 3) burn subtitles onto clip using ffmpeg
        burned_path = f"{self.video_type}_burned.mp4"
        self.burn_subtitles(clip_path, sub_path, burned_path)

        # 4) overlay timed content images (with bounce) and character avatar
        has_valid_cues = image_cues and any(c.processed_path for c in image_cues if c.processed_path)
        has_overlays = has_valid_cues or (self.avatar_path and os.path.isfile(self.avatar_path))
        
        if has_overlays:
            composited_path = f"{self.video_type}_composited.mp4"
            self._composite_images(burned_path, composited_path, image_cues)
            video_for_audio = composited_path
        else:
            composited_path = None
            video_for_audio = burned_path

        # 5) attach provided audio to the video using ffmpeg (copy video stream, replace audio)
        video_abs = os.path.abspath(video_for_audio).replace('\\', '/')
        audio_abs = os.path.abspath(self.audio_path).replace('\\', '/')
        final_abs = os.path.abspath(output_path).replace('\\', '/')

        cmd2 = [
            ffmpeg_exe(), "-y",
            "-i", video_abs,
            "-i", audio_abs,
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            final_abs,
        ]
        subprocess.run(cmd2, check=True)

        # optional cleanup
        if cleanup:
            cleanup_files = [clip_path, burned_path, sub_path]
            if composited_path:
                cleanup_files.append(composited_path)
            for p in cleanup_files:
                try:
                    os.remove(p)
                except Exception:
                    pass

        print(f"Generated final video: {final_abs}")
        return final_abs

    def _format_timestamp(self, seconds):
        """Format seconds -> 'HH:MM:SS,mmm' for SRT"""
        if seconds < 0:
            seconds = 0.0
        millis = int(round((seconds - math.floor(seconds)) * 1000))
        total_seconds = int(math.floor(seconds))
        s = total_seconds % 60
        total_minutes = total_seconds // 60
        m = total_minutes % 60
        h = total_minutes // 60
        return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"
    
    def _format_ass_timestamp(self, seconds):
        """Format seconds -> 'H:MM:SS.cc' for ASS format"""
        if seconds < 0:
            seconds = 0.0
        centisecs = int(round((seconds - math.floor(seconds)) * 100))
        total_seconds = int(math.floor(seconds))
        s = total_seconds % 60
        total_minutes = total_seconds // 60
        m = total_minutes % 60
        h = total_minutes // 60
        return f"{h}:{m:02d}:{s:02d}.{centisecs:02d}"
    
    def generate_srt(self, output_path, max_words=7):
        """Generate an SRT file from subtitle_text and audio duration"""
        chunks = self._chunk_subtitle_text(max_words=max_words)
        with open(output_path, 'w', encoding='utf-8') as f:
            for idx, c in enumerate(chunks, start=1):
                start_ts = self._format_timestamp(c['start'])
                end_ts = self._format_timestamp(c['end'])
                f.write(f"{idx}\n{start_ts} --> {end_ts}\n{c['text']}\n\n")
        print(f"Wrote SRT to {output_path}")

    def generate_ass_karaoke(self, output_path, max_words=3):
        """Generate ASS subtitle file with karaoke-style word highlighting.

        Simple approach:
        - Get word-level timestamps from Whisper
        - Group into chunks of max_words
        - One Dialogue event per chunk (start=first word, end=last word)
        - Use ASS \\kf tags for per-word highlight timing within each event
        """
        word_timings = self._get_word_timings()
        if not word_timings:
            print("No word timings available — skipping subtitle generation")
            return

        # ASS header — 1080x1920 portrait, center-aligned, large bold text
        ass_lines = [
            "[Script Info]",
            "Title: Karaoke Subtitles",
            "ScriptType: v4.00+",
            "WrapStyle: 0",
            f"PlayResX: {FRAME_W}",
            f"PlayResY: {FRAME_H}",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            # PrimaryColour=white, SecondaryColour=yellow (karaoke fill target)
            # Alignment 5 = center-center
            f"Style: K,Arial,80,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
            f"-1,0,0,0,100,100,2,0,1,5,2,5,40,40,0,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]

        # Group words into chunks
        chunks = []
        for i in range(0, len(word_timings), max_words):
            chunks.append(word_timings[i:i + max_words])

        # One Dialogue event per chunk
        for chunk in chunks:
            chunk_start = chunk[0]['start']
            chunk_end = chunk[-1]['end']

            # Build text with \kf tags for each word
            # \kf<duration_cs> = karaoke fill, duration in centiseconds
            parts = []
            for j, wt in enumerate(chunk):
                # Duration this word is highlighted (centiseconds)
                word_dur_cs = max(1, int((wt['end'] - wt['start']) * 100))
                parts.append(f"{{\\kf{word_dur_cs}}}{wt['word']}")

            text = " ".join(parts)
            start_ts = self._format_ass_timestamp(chunk_start)
            end_ts = self._format_ass_timestamp(chunk_end)
            ass_lines.append(
                f"Dialogue: 0,{start_ts},{end_ts},K,,0,0,0,,{text}"
            )

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(ass_lines))

        print(f"Wrote ASS karaoke subtitles to {output_path}")