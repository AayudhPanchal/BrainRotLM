"""
Build a voice-clone reference from the best parts of a longer recording.

Reads public/media/voices/originals/<voice>.wav, keeps the given (start, end)
segments in order, and writes them joined to public/media/voices/<voice>.wav.
Update that voice's transcript in config/voice_data.py to match what is kept.

    python misc/audio_cutter.py michael 1 5 8 12      # keeps 1-5 s and 8-12 s
"""

import argparse
import os
import sys
from typing import List, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.characters import CHARACTERS, VOICE_DIR  # noqa: E402

ORIGINALS_DIR = os.path.join(VOICE_DIR, "originals")


def cut_reference(voice: str, segments: List[Tuple[float, float]]) -> str:
    """Join `segments` (seconds) of the voice's original recording into its reference clip."""
    source = os.path.join(ORIGINALS_DIR, f"{voice}.wav")
    if not os.path.isfile(source):
        raise FileNotFoundError(f"No original recording at {source}")
    audio, sr = sf.read(source, dtype="float32")
    duration = len(audio) / sr
    for start, end in segments:
        if not 0 <= start < end <= duration:
            raise ValueError(f"Segment {start}-{end}s is not inside the {duration:.1f}s recording")

    clip = np.concatenate([audio[int(start * sr):int(end * sr)] for start, end in segments])
    output = os.path.join(VOICE_DIR, f"{voice}.wav")
    sf.write(output, clip, sr)
    return output


def _segments(times: List[float]) -> List[Tuple[float, float]]:
    if len(times) % 2:
        raise argparse.ArgumentTypeError("times come in pairs: start end [start end ...]")
    return list(zip(times[0::2], times[1::2]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("voice", choices=list(CHARACTERS))
    parser.add_argument("times", type=float, nargs="+", help="start end [start end ...] in seconds")
    args = parser.parse_args()
    try:
        segments = _segments(args.times)
    except argparse.ArgumentTypeError as e:
        parser.error(str(e))
    output = cut_reference(args.voice, segments)
    seconds = sum(end - start for start, end in segments)
    print(f"Saved {seconds:.1f}s reference ({len(segments)} segments) to {output}")


if __name__ == "__main__":
    main()
