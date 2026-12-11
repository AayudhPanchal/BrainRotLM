#!/usr/bin/env python3
"""
Checks a finished reel against its promises, from the file itself and its QA report.

    python scripts/verify_reel.py outputs/how_dns_works.mp4 [more.mp4 ...]

    size        1080x1920 video
    frame rate  30 fps
    loudness    integrated loudness about -14 LUFS (FFmpeg's ebur128 filter, within 1 LU)
    voices      every voiced line passed its checks or is logged as a voice fallback

Prints one JSON object per reel; exits non-zero if any check fails.
"""

import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.reel_report import voice_fallback  # noqa: E402
from services.ffmpeg_utils import ffmpeg_exe  # noqa: E402

TARGET_SIZE = (1080, 1920)
TARGET_FPS = 30.0
TARGET_LUFS, LUFS_TOLERANCE = -14.0, 1.0


def probe(video: str) -> dict:
    """Size, frame rate and integrated loudness, read by FFmpeg."""
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostats", "-i", video, "-map", "0:a:0",
                          "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    size = re.search(r"Video: .*?, (\d{3,5})x(\d{3,5})", out)
    fps = re.search(r"([\d.]+) fps", out)
    loudness = re.findall(r"I:\s+(-?[\d.]+) LUFS", out)
    return {"size": [int(size.group(1)), int(size.group(2))] if size else None,
            "fps": float(fps.group(1)) if fps else None,
            "lufs": float(loudness[-1]) if loudness else None}      # the last one is the summary


def verify(video: str) -> dict:
    result = {"video": video, **probe(video)}
    with open(os.path.splitext(video)[0] + ".report.json", encoding="utf-8") as f:
        report = json.load(f)
    lines = [line for line in report["lines"] if "passed_qa" in line]      # silent beats have no take
    fallbacks = sum(voice_fallback(line) is not None for line in lines)
    voiced, passed = len(lines), len(lines) - fallbacks
    result.update(duration=report["duration_seconds"], voiced_lines=voiced, passed_qa=passed,
                  voice_fallbacks=fallbacks, pass_rate=round(passed / voiced, 3) if voiced else None,
                  fallback_rate=round(fallbacks / voiced, 3) if voiced else None,
                  warnings=report["warnings"])
    result["checks"] = {
        "size": result["size"] == list(TARGET_SIZE),
        "fps": result["fps"] is not None and abs(result["fps"] - TARGET_FPS) < 0.01,
        "loudness": result["lufs"] is not None and abs(result["lufs"] - TARGET_LUFS) <= LUFS_TOLERANCE,
        "every_line_passed_or_logged": passed + fallbacks == voiced,
    }
    return result


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    results = [verify(video) for video in sys.argv[1:]]
    for result in results:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if all(all(r["checks"].values()) for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
