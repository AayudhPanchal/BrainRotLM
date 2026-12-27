#!/usr/bin/env python3
"""
Prepares each character's recording in public/media/voices/originals/ as reference clips for cloning.

    python scripts/prepare_original_voices.py              every character with a recording
    python scripts/prepare_original_voices.py michael      just these

Writes private_refs/<key>/ (gitignored): the chosen clips, their transcripts, the character's average
voice and the acceptance threshold (services/voice_prep.py explains each step), and lines.json, everything
the character says, for the writer's voice sample (services/voice_samples.py). Already prepared
characters are skipped unless their recording changed. main.py runs this by itself when a cast
member has a recording but no manifest yet.
"""

import argparse
import glob
import json
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.settings import settings  # noqa: E402
from services.voice_prep import prepare  # noqa: E402
from services.voice_samples import transcribe_lines  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("voices", nargs="*", help="character keys (default: every recording)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    voices = args.voices or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(settings.ORIGINALS_DIR, "*.wav")))
    failed = []
    for voice in voices:
        path = prepare(voice)
        if not path:
            failed.append(voice)
            continue
        transcribe_lines(voice)
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
        print(f"{voice}: {len(manifest['clips'])} clips, threshold {manifest['threshold']}, "
              f"{manifest['speech_minutes']} of {manifest['source_minutes']} min kept as the main voice")
    if failed:
        print("No usable clips (the designed voice will be used): " + ", ".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
