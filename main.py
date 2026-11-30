#!/usr/bin/env python3
"""
BrainRotLM — Automated Short-Form Video Generator

Command-line interface for generating "brain rot" style reels from any topic.
Uses LLM-powered script generation, voice cloning, and automated video
assembly with karaoke subtitles and image overlays.

Usage:
    python main.py --topic "RAG Chunking Techniques"
    python main.py --topic "Why SLMs are the Future" --voice dwight --theme subway_surfers
    python main.py --topic "Transformers Explained" --voice jim -o my_reel.mp4
    python main.py --list
"""

import argparse
import sys
import os


# ── Available options ─────────────────────────────────────────────────────

AVAILABLE_VOICES = ["michael", "dwight", "jim", "creed"]
AVAILABLE_THEMES = ["minecraft", "subway_surfers"]


def list_options():
    """Print available voices and video themes."""
    print()
    print("=" * 50)
    print("  BrainRotLM - Available Options")
    print("=" * 50)
    print()
    print("  Voices:")
    for v in AVAILABLE_VOICES:
        print(f"      - {v}")
    print()
    print("  Video Themes:")
    for t in AVAILABLE_THEMES:
        print(f"      - {t}")
    print()
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        prog="BrainRotLM",
        description=(
            "Generate 'brain rot' style short-form videos from any topic. "
            "Combines LLM script generation, voice cloning (Qwen3-TTS), "
            "and automated video assembly with karaoke subtitles."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --topic \"RAG Chunking Techniques\"\n"
            "  python main.py --topic \"Why SLMs are the Future\" --voice dwight\n"
            "  python main.py --topic \"Transformers\" --theme subway_surfers\n"
            "  python main.py --list\n"
        ),
    )

    parser.add_argument(
        "--topic", "-t",
        type=str,
        help="The topic to generate a reel about (required unless --list is used)",
    )
    parser.add_argument(
        "--voice", "-v",
        type=str,
        default="michael",
        choices=AVAILABLE_VOICES,
        help=f"Character voice to use (default: michael)",
    )
    parser.add_argument(
        "--theme",
        type=str,
        default="minecraft",
        choices=AVAILABLE_THEMES,
        help="Background video theme (default: minecraft)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="final_video.mp4",
        help="Output file path (default: final_video.mp4)",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=250,
        help="Maximum words in the generated script (default: 250)",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=120,
        help="Minimum words in the generated script (default: 120)",
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List available voices and themes, then exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Initialise all services and generate a script, but skip audio/video",
    )

    args = parser.parse_args()

    # ── --list mode ───────────────────────────────────────────────────
    if args.list:
        list_options()
        return

    # ── Validate topic is provided ────────────────────────────────────
    if not args.topic:
        parser.error("--topic is required. Use --list to see available options.")

    # ── Dry-run mode ──────────────────────────────────────────────────
    if args.dry_run:
        print("\nDry-run mode -- generating script only (no audio/video)\n")
        
        from core.script_generator import ScriptGenerator

        # Resolve LLM provider from ENV
        from config.settings import settings
        if settings.ENV == "CLOUD":
            from providers.llm.groq_llm import GroqLLMProvider
            llm_provider = GroqLLMProvider()
        else:
            from providers.llm.ollama_llm import OllamaLLMProvider
            llm_provider = OllamaLLMProvider()

        script_gen = ScriptGenerator(llm_provider)
        result = script_gen.generate_script(
            topic=args.topic,
            voice=args.voice,
            min_words=args.min_words,
            max_words=args.max_words,
        )

        print("\n" + "=" * 70)
        print("  Generated Script:")
        print("=" * 70)
        print(result.script)
        print("=" * 70)
        print("\n  Image Queries:")
        for i, q in enumerate(result.image_queries, 1):
            print(f"    Q{i}: {q}")
        print(f"\n  Word count: {len(result.script.split())}")
        print(f"  Voice: {args.voice}")
        print(f"  Dry-run complete -- no audio or video generated.")
        return

    # ── Full pipeline ─────────────────────────────────────────────────
    from core.pipeline import ReelPipeline

    pipeline = ReelPipeline()
    final_path = pipeline.generate_reel(
        topic=args.topic,
        voice=args.voice,
        video_theme=args.theme,
        output_path=args.output,
        min_words=args.min_words,
        max_words=args.max_words,
    )

    print(f"\nDone! Your reel is at: {final_path}")


if __name__ == "__main__":
    main()
