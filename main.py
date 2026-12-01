#!/usr/bin/env python3
"""
BrainRotLM — Automated Short-Form Video Generator

Turns any computer-science topic into a "brain rot" explainer reel: characters
from The Office talk it through (LLM-written), voiced with cloned TTS, over
gameplay footage with diagrams/code cards and karaoke subtitles.

Usage:
    python main.py --topic "How DNS works"
    python main.py --topic "Two Sum LeetCode problem"
    python main.py --topic "Virtual memory and paging" --cast jim,creed
    python main.py --topic "Sliding window technique" --cast jim,dwight --theme subway_surfers
    python main.py --topic "Backpropagation" --cast dwight          # one narrator (monologue)
    python main.py --topic "Binary search" --dry-run                 # script only
    python main.py --script-file outputs/binary_search_script.json --preview  # fast visual check, no TTS
    python main.py --script-file outputs/binary_search_script.json  # re-render an edited script
    python main.py --list
"""

import argparse
import logging
import sys

AVAILABLE_VOICES = ["michael", "dwight", "jim", "creed"]
AVAILABLE_THEMES = ["minecraft", "subway_surfers", "fractal", "aurora"]   # see services.dialogue_video

log = logging.getLogger("brainrotlm")


def list_options():
    print("\nVoices / cast: " + ", ".join(AVAILABLE_VOICES))
    print("Themes:        " + ", ".join(AVAILABLE_THEMES))
    print("Cast:          two or more = dialogue (the first asks), one = monologue (narrator)\n")


def parse_cast(value: str):
    cast = [c.strip().lower() for c in value.split(",") if c.strip()]
    bad = [c for c in cast if c not in AVAILABLE_VOICES]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown cast {bad}; choose from {AVAILABLE_VOICES}")
    if not cast:
        raise argparse.ArgumentTypeError("cast needs at least one character, e.g. michael,dwight")
    return cast


def configure_logging(verbosity: int) -> None:
    """INFO by default; -V adds DEBUG, -q shows warnings only. Third-party chatter stays quiet."""
    level = {-1: logging.WARNING, 0: logging.INFO}.get(verbosity, logging.DEBUG)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    for noisy in ("httpx", "httpcore", "faster_whisper", "urllib3", "primp", "ddgs"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="BrainRotLM",
        description="Generate brain-rot explainer reels about any computer-science topic.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage:")[1],
    )
    parser.add_argument("--topic", "-t", help='CS topic to explain, e.g. "How TCP handshakes work"')
    parser.add_argument("--cast", type=parse_cast, default=["michael", "dwight"],
                        help="Comma-separated characters; the FIRST asks, the rest explain. "
                             "A single character narrates alone (default: michael,dwight)")
    parser.add_argument("--mode", choices=["dialogue", "monologue"], default="dialogue",
                        help="monologue = shorthand for --cast <voice>")
    parser.add_argument("--voice", "-v", default="michael", choices=AVAILABLE_VOICES,
                        help="Narrator for --mode monologue")
    parser.add_argument("--lines", type=int, default=14,
                        help="Approximate number of lines (default: 14 ≈ 45 s, the Reels sweet spot)")
    parser.add_argument("--script-file", help="Render an existing script JSON (skips the LLM)")
    parser.add_argument("--theme", default="minecraft", choices=AVAILABLE_THEMES)
    parser.add_argument("--output", "-o", help="Output MP4 path (default: outputs/<topic>.mp4)")
    parser.add_argument("--dry-run", action="store_true", help="Write the script only; no audio/video")
    parser.add_argument("--drawn-visuals-only", action="store_true",
                        help="Never use searched images: every card is drawn (flow/layers/code/keypoint), "
                             "so no picture can show the wrong thing")
    parser.add_argument("--fresh-voices", action="store_true",
                        help="Re-voice every line instead of reusing cached takes of unchanged lines")
    parser.add_argument("--preview", action="store_true",
                        help="Render with silent audio + estimated timings (seconds, not minutes) to check visuals")
    parser.add_argument("--list", "-l", action="store_true", help="List voices and themes")
    parser.add_argument("--verbose", "-V", action="store_const", const=1, dest="verbosity", default=0,
                        help="Debug logging")
    parser.add_argument("--quiet", "-q", action="store_const", const=-1, dest="verbosity",
                        help="Only warnings and errors")
    return parser


def run(args, parser) -> None:
    from core.dialogue_pipeline import DialogueReelPipeline
    from core.script_model import DialogueScript

    cast = [args.voice] if args.mode == "monologue" else args.cast
    pipeline = DialogueReelPipeline(reuse_voices=not args.fresh_voices,
                                    drawn_visuals_only=args.drawn_visuals_only)
    script = None
    if args.script_file:
        script = DialogueScript.from_json(args.script_file)
    elif not args.topic:
        parser.error("--topic (or --script-file) is required. Use --list to see options.")

    if args.dry_run:
        script = script or pipeline.write_script(args.topic, cast, args.lines)
        print("\n" + script.pretty())
        print(f"\n{len(script.lines)} lines, {script.word_count} words, {len(script.visuals)} visuals")
        return

    final = pipeline.generate_reel(
        topic=args.topic, cast=cast, theme=args.theme,
        output_path=args.output, lines=args.lines, script=script, preview=args.preview,
    )
    print(f"\nDone! Your reel is at: {final}")


def main():
    # Windows consoles default to cp1252; LLM output may contain any Unicode.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.verbosity)

    if args.list:
        list_options()
        return
    try:
        run(args, parser)
    except KeyboardInterrupt:
        log.warning("Interrupted. Finished lines are cached; re-run to continue.")
        sys.exit(130)
    except Exception as e:  # one clear message for users; full traceback with -V
        log.debug("Traceback:", exc_info=True)
        log.error(f"{type(e).__name__}: {e}")
        if args.verbosity < 1:
            log.error("Re-run with -V for the full traceback.")
        sys.exit(1)


if __name__ == "__main__":
    main()
