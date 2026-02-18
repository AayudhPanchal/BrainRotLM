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

class VideoGenerator():
    
    def __init__(self, video_type, audio_path, subtitle_text):

        if video_type not in ['subway_surfers', 'minecraft']:
            raise ValueError("The video type is not supported.")
        self.audio_path = audio_path
        # duration in seconds (float)
        self.audio_duration = self._get_audio_length(audio_path)
        # integer clip length (seconds) used for cutting video
        self.video_length = int(math.ceil(self.audio_duration))
        self.subtitle_text = subtitle_text
        self.video_type = video_type
        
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
        """Cuts a random clip of duration self.video_length
        """
        # choose a random clip long enough to hold the audio
        self.video_path = os.path.join('public', 'media', 'videos', f"{self.video_type.lower()}.mp4")
        video_type_duration = self._get_video_type_length(self.video_type)
        clip_length = self.video_length + 2  # small buffer
        max_start = max(0, int(video_type_duration - clip_length))
        start_time = random.randint(0, max_start) if max_start > 0 else 0
        end_time = start_time + clip_length
        print(f"{self.video_path}, {start_time}, {end_time}")
        with VideoFileClip(self.video_path) as clip:
            subclip = clip.subclipped(start_time, min(end_time, clip.duration))
            out_name = f"{self.video_type}_video.mp4"
            subclip.write_videofile(out_name, codec="libx264", audio_codec="aac")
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
        
    def _chunk_subtitle_text(self, max_words=7):
        """Splits subtitle_text into chunks and assigns times based on audio duration.
        Returns list of dicts: {'start': float, 'end': float, 'text': str}
        """
        words = self.subtitle_text.split()
        num_words = len(words)
        if num_words == 0:
            return []
        per_word = self.audio_duration / num_words if getattr(self, 'audio_duration', 0) > 0 else 0.5
        chunks = []
        i = 0
        while i < num_words:
            j = min(i + max_words, num_words)
            chunk_words = words[i:j]
            start = i * per_word
            end = j * per_word
            chunks.append({
                'start': max(0.0, start),
                'end': min(self.audio_duration, end),
                'text': " ".join(chunk_words)
            })
            i = j
        return chunks

    def _get_word_timings(self):
        """Get individual word timings for karaoke effect.
        Returns list of dicts: {'start': float, 'end': float, 'word': str}
        """
        words = self.subtitle_text.split()
        num_words = len(words)
        if num_words == 0:
            return []
        per_word = self.audio_duration / num_words if self.audio_duration > 0 else 0.5
        
        word_timings = []
        for i, word in enumerate(words):
            start = i * per_word
            end = (i + 1) * per_word
            word_timings.append({
                'start': max(0.0, start),
                'end': min(self.audio_duration, end),
                'word': word
            })
        return word_timings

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
            "ffmpeg", "-y",
            "-i", input_abs,
            "-vf", vf,
            "-c:v", "libx264",
            "-c:a", "copy",
            output_abs,
        ]

        subprocess.run(cmd, check=True)

    def generate_video(self, output_path='final_video.mp4', max_words=7, cleanup=True):
        """Full pipeline: cut video clip, generate karaoke subtitles, burn subtitles, attach audio.

        Args:
            output_path: Path for final video
            max_words: Maximum words per subtitle line
            cleanup: Remove intermediate files

        Returns path to final video file.
        """
        # 1) cut a video clip matching audio length
        clip_path = self._get_video_clip()

        # 2) generate karaoke-style ASS subtitles
        sub_path = f"{self.video_type}_subs.ass"
        self.generate_ass_karaoke(sub_path, max_words=max_words)

        # 3) burn subtitles onto clip using ffmpeg
        burned_path = f"{self.video_type}_burned.mp4"
        self.burn_subtitles(clip_path, sub_path, burned_path)

        # 4) attach provided audio to the burned video using ffmpeg (copy video stream, replace audio)
        burned_abs = os.path.abspath(burned_path).replace('\\', '/')
        audio_abs = os.path.abspath(self.audio_path).replace('\\', '/')
        final_abs = os.path.abspath(output_path).replace('\\', '/')

        cmd2 = [
            "ffmpeg", "-y",
            "-i", burned_abs,
            "-i", audio_abs,
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            final_abs,
        ]
        subprocess.run(cmd2, check=True)

        # optional cleanup
        if cleanup:
            for p in (clip_path, burned_path, sub_path):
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

    def generate_ass_karaoke(self, output_path, max_words=7):
        """Generate ASS subtitle file with karaoke-style word highlighting.
        
        Only the word being spoken is highlighted in bright yellow, others remain white/neutral.
        """
        word_timings = self._get_word_timings()
        
        # ASS file header with styling
        # Colors in ASS are &HAABBGGRR (Alpha, Blue, Green, Red in hex)
        # &H00FFFFFF = white, &H0000FFFF = bright cyan/yellow
        ass_content = [
            "[Script Info]",
            "Title: Karaoke Subtitles",
            "ScriptType: v4.00+",
            "WrapStyle: 0",
            "PlayResX: 640",
            "PlayResY: 360",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Karaoke,Arial,36,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2.5,1,2,10,10,25,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
        ]
        
        # Group words into chunks for better readability
        chunks = []
        current_chunk = []
        for i, wt in enumerate(word_timings):
            current_chunk.append(wt)
            if len(current_chunk) >= max_words or i == len(word_timings) - 1:
                chunks.append(current_chunk)
                current_chunk = []
        
        # For each chunk, create subtitle events where only the current word is highlighted
        for chunk in chunks:
            if not chunk:
                continue
            
            # For each word in the chunk, create an event showing all words
            # but with color override to highlight only the current word
            for idx, current_word_timing in enumerate(chunk):
                word_start = self._format_ass_timestamp(current_word_timing['start'])
                word_end = self._format_ass_timestamp(current_word_timing['end'])
                
                # Build text with all words, highlighting only the current one
                text_parts = []
                for i, wt in enumerate(chunk):
                    if i == idx:
                        # Highlight current word with color override
                        text_parts.append(f"{{\\c&H00FFFF&}}{wt['word']}{{\\c}}")
                    else:
                        # Normal white color
                        text_parts.append(wt['word'])
                
                full_text = " ".join(text_parts)
                ass_content.append(f"Dialogue: 0,{word_start},{word_end},Karaoke,,0,0,0,,{full_text}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(ass_content))
        
        print(f"Wrote ASS karaoke subtitles to {output_path}")

        
vid_gen = VideoGenerator('minecraft', 'clones/voice_clone_jim.wav', 'Tomorrow at lunch I can tell you what a great boss you turned out to be')
vid_gen.generate_video()