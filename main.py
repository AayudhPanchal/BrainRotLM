#!/usr/bin/env python3
"""
BrainRotLM — Automated Short-Form Video Generator

Turns any topic into a "brain rot" explainer reel: two animated cartoon
characters talk it through (written by a local LLM), in voices cloned from
their recordings (or designed ones), over gameplay footage with diagrams/code
cards and karaoke subtitles. Everything runs locally.

Usage:
    python main.py --topic "How DNS works"                          # pick the characters from a menu
    python main.py --topic "Two Sum LeetCode problem"
    python main.py --topic "How does ChatGPT actually work?" --cast michael,dwight --duration 45
    python main.py --topic "Sliding window technique" --theme subway_surfers
    python main.py --topic "Backpropagation" --cast dwight          # one narrator (monologue)
    python main.py --topic "How DNS works" --layout split --captions tiktok_blast   # split-screen look
    python main.py --topic "Binary search" --dry-run                 # script only
    python main.py --script-file outputs/binary_search_script.json --preview  # fast visual check, no TTS
    python main.py --script-file outputs/binary_search_script.json  # re-render an edited script
    python main.py --list
"""

import argparse
import logging
import sys

from config.reel_style import (CAPTION_STYLES, DEFAULT_CAPTIONS, DEFAULT_LAYOUT, DEFAULT_PRESENCE, LAYOUTS,
                               PRESENCES)
from config.characters import CHARACTERS, DEFAULT_CAST
from config.settings import settings

from core.cast_picker import ask_for_cast, menu, parse_cast
from core.dialogue_pipeline import generate_video  # noqa: E402,F401  (python API)

AVAILABLE_THEMES = ["minecraft", "subway_surfers", "fractal", "aurora", "island"]   # see services.dialogue_video

log = logging.getLogger("brainrotlm")


def list_options():
    print(f"\nCharacters:\n{menu()}\n")
    print("Themes:        " + ", ".join(AVAILABLE_THEMES))
    print("Layouts:       " + ", ".join(LAYOUTS))
    print("Captions:      " + ", ".join(CAPTION_STYLES))
    print("Cast:          two = dialogue (the first asks), one = monologue (narrator)\n")


def cast_argument(value: str):
    try:
        return parse_cast(value)
    except ValueError as problem:
        raise argparse.ArgumentTypeError(str(problem))


def choose_cast(args):
    """The cast named on the command line, or else picked from the menu when someone is there to pick."""
    if args.mode == "monologue":
        return [args.voice]
    if args.cast:
        return args.cast
    return ask_for_cast() if sys.stdin.isatty() else DEFAULT_CAST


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
        description="Generate brain-rot explainer reels about any topic, fully locally.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage:")[1],
    )
    parser.add_argument("--topic", "-t", help='CS topic to explain, e.g. "How TCP handshakes work"')
    parser.add_argument("--cast", type=cast_argument,
                        help="One or two characters, e.g. michael,dwight: the FIRST asks, the second explains. "
                             "A single character narrates alone (default: pick from a menu)")
    parser.add_argument("--mode", choices=["dialogue", "monologue"], default="dialogue",
                        help="monologue = shorthand for --cast <voice>")
    parser.add_argument("--voice", "-v", default=DEFAULT_CAST[0], choices=list(CHARACTERS),
                        help="Narrator for --mode monologue")
    parser.add_argument("--duration", type=int, default=45,
                        help="Target reel length in seconds (default: 45, the Reels sweet spot)")
    parser.add_argument("--script-file", help="Render an existing script JSON (skips the LLM)")
    parser.add_argument("--theme", default="minecraft", choices=AVAILABLE_THEMES)
    parser.add_argument("--layout", choices=list(LAYOUTS),
                        help="classic = gameplay fills the frame; split = explainer panel on top, "
                             f"gameplay below (default: what suits the cast, usually {DEFAULT_LAYOUT})")
    parser.add_argument("--captions", default=DEFAULT_CAPTIONS, choices=list(CAPTION_STYLES),
                        help=f"Caption style (default: {DEFAULT_CAPTIONS})")
    parser.add_argument("--presence", default=DEFAULT_PRESENCE, choices=PRESENCES,
                        help="How the cast appears: animated = drawn figures, plates = animated name plates "
                             f"(default: {DEFAULT_PRESENCE})")
    parser.add_argument("--voice-source", default=settings.VOICE_SOURCE, choices=["original", "designed"],
                        help="original = clone each character from its recordings in public/media/voices/originals/ "
                             "(prepared automatically; falls back to the designed voice per line, logged in the QA "
                             "report); designed = the voices designed from the characters' descriptions "
                             "(default: original)")
    parser.add_argument("--start-fresh", action="store_true",
                        help="Ignore the progress saved by an interrupted run of the same reel")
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

    if not args.topic and not args.script_file:
        parser.error("--topic (or --script-file) is required. Use --list to see options.")
    script = DialogueScript.from_json(args.script_file) if args.script_file else None
    cast = script.cast if script else choose_cast(args)
    pipeline = DialogueReelPipeline(reuse_voices=not args.fresh_voices,
                                    drawn_visuals_only=args.drawn_visuals_only,
                                    start_fresh=args.start_fresh,
                                    voice_source=args.voice_source)

    if args.dry_run:
        script = script or pipeline.write_script(args.topic, cast, args.duration)
        print("\n" + script.pretty())
        print(f"\n{len(script.lines)} lines, {script.word_count} words, {len(script.visuals)} visuals")
        return

    final = pipeline.generate_reel(
        topic=args.topic, cast=cast, theme=args.theme,
        output_path=args.output, duration=args.duration, script=script, preview=args.preview,
        layout=args.layout, captions=args.captions, presence=args.presence,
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
