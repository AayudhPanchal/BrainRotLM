import os
from typing import Optional

from config.settings import settings
from core.script_generator import ScriptGenerator
from services.qwen_tts_generator import VoiceGenerator
from services.image_fetcher import ImageFetcher
from services.video_generator import VideoGenerator


def _get_llm_provider():
    """Resolve the LLM provider (see providers.llm.factory)."""
    from providers.llm.factory import get_llm_provider
    return get_llm_provider()


class ReelPipeline:
    """Orchestrates the full topic-to-reel video generation pipeline.

    Usage::

        pipeline = ReelPipeline()
        video_path = pipeline.generate_reel(
            topic="RAG Chunking Techniques",
            voice="michael",
            video_theme="minecraft",
        )
    """

    def __init__(self):
        """Initialise all sub-services.

        The LLM provider is chosen automatically from the ENV variable
        in your .env file (CLOUD -> Groq, LOCAL -> Ollama).
        """
        print("=" * 70)
        print("  BrainRotLM - Reel Pipeline")
        print("=" * 70)
        print(f"  Environment : {settings.ENV}")
        print()

        # --- LLM + Script Generator ---
        llm_provider = _get_llm_provider()
        self.script_gen = ScriptGenerator(llm_provider)

        # --- TTS Voice Generator ---
        self.voice_gen = VoiceGenerator()

        # --- Image Fetcher ---
        self.image_fetcher = ImageFetcher(cache_dir=settings.IMAGE_CACHE_DIR)

        # --- Temp directory ---
        self.temp_dir = settings.TEMP_DIR
        os.makedirs(self.temp_dir, exist_ok=True)

        print()
        print("All services initialised. Ready to generate reels.")
        print("=" * 70)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_reel(
        self,
        topic: str,
        voice: str = "michael",
        video_theme: str = "minecraft",
        output_path: str = "final_video.mp4",
        min_words: int = 120,
        max_words: int = 250,
    ) -> str:
        """Run the full pipeline: topic -> finished reel video.

        Args:
            topic:       The subject to turn into a reel.
            voice:       Character voice key (michael, dwight, jim, creed).
            video_theme: Background footage style (minecraft or subway_surfers).
            output_path: Where to write the final MP4.
            min_words:   Minimum word count for the generated script.
            max_words:   Maximum word count for the generated script.

        Returns:
            Absolute path to the generated video file.
        """
        self._print_step(0, "Starting reel generation")
        print(f"  Topic : {topic}")
        print(f"  Voice : {voice}")
        print(f"  Theme : {video_theme}")
        print()

        # Step 1: Generate narration script + image search queries (single LLM call)
        self._print_step(1, "Generating narration script + image queries")
        result = self.script_gen.generate_script(
            topic=topic,
            voice=voice,
            min_words=min_words,
            max_words=max_words,
            segment_count=3,
        )
        script = result.script
        image_queries = result.image_queries
        print(f"\n--- Script Preview ---")
        preview = script[:300] + ("..." if len(script) > 300 else "")
        print(preview)
        print(f"--- End Preview ({len(script.split())} words) ---\n")

        # Step 2: Generate voice-cloned audio
        self._print_step(2, "Generating voice-cloned audio")
        audio_path = os.path.join(self.temp_dir, "audio.wav")
        self.voice_gen.generate_audio(
            text=script,
            voice=voice,
            output_path=audio_path,
        )
        print(f"  Audio saved to: {audio_path}")

        # Step 3: Fetch timed content images (one per script segment)
        image_cues = []
        if settings.IMAGE_OVERLAY_ENABLED:
            self._print_step(3, "Fetching timed content images")
            import wave
            with wave.open(audio_path, 'rb') as wf:
                audio_duration = wf.getnframes() / float(wf.getframerate())
            image_cues = self.image_fetcher.get_timed_content_images(
                script=script,
                audio_duration=audio_duration,
                topic=topic,
                pre_queries=image_queries,
                segment_count=3,
            )
        else:
            self._print_step(3, "Image overlay disabled - skipping")

        # Step 4: Assemble final video
        self._print_step(4, "Assembling final video")
        video_gen = VideoGenerator(
            video_type=video_theme,
            audio_path=audio_path,
            subtitle_text=script,
            voice=voice,
        )
        final_path = video_gen.generate_video(
            output_path=output_path,
            image_cues=image_cues if image_cues else None,
        )

        print()
        print("=" * 70)
        print(f"  [OK] Reel generated successfully!")
        print(f"  [>] Output: {os.path.abspath(final_path)}")
        print("=" * 70)

        return os.path.abspath(final_path)

    # ------------------------------------------------------------------
    # Quick generation -- skip TTS, for testing video assembly only
    # ------------------------------------------------------------------

    def generate_reel_from_script(
        self,
        script: str,
        audio_path: str,
        voice: str = "michael",
        video_theme: str = "minecraft",
        output_path: str = "final_video.mp4",
    ) -> str:
        """Generate a reel from a pre-written script and existing audio file.

        Useful when you already have the narration text and audio and only
        need the video assembly step (image fetch + video compositing).

        Args:
            script:      The narration text (used for subtitles & image search).
            audio_path:  Path to the pre-generated WAV audio file.
            voice:       Character voice key (for avatar selection).
            video_theme: Background footage style.
            output_path: Where to write the final MP4.

        Returns:
            Absolute path to the generated video file.
        """
        self._print_step(1, "Using provided script & audio")
        print(f"  Script length: {len(script.split())} words")
        print(f"  Audio: {audio_path}")

        # Fetch one content image, shown for the whole video
        image_cues = []
        if settings.IMAGE_OVERLAY_ENABLED:
            self._print_step(2, "Fetching content image")
            content_image_path = self.image_fetcher.get_content_image(script)
            if content_image_path:
                from services.image_fetcher import ImageCue
                from services.ffmpeg_utils import media_duration
                image_cues = [ImageCue(0.0, media_duration(audio_path), "", processed_path=content_image_path)]

        # Assemble video
        self._print_step(3, "Assembling final video")
        video_gen = VideoGenerator(
            video_type=video_theme,
            audio_path=audio_path,
            subtitle_text=script,
            voice=voice,
        )
        final_path = video_gen.generate_video(
            output_path=output_path,
            image_cues=image_cues or None,
        )

        print()
        print("=" * 70)
        print(f"  [OK] Reel generated successfully!")
        print(f"  [>] Output: {os.path.abspath(final_path)}")
        print("=" * 70)

        return os.path.abspath(final_path)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _print_step(number: int, message: str):
        """Pretty-print a pipeline step header."""
        if number == 0:
            print(f"\n{'-' * 70}")
            print(f"  {message}")
            print(f"{'-' * 70}")
        else:
            print(f"\n  > Step {number}: {message}")
