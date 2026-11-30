"""Small helpers for locating and calling FFmpeg."""

import functools
import re
import shutil
import subprocess


@functools.lru_cache(maxsize=None)
def ffmpeg_exe() -> str:
    """Return a usable ffmpeg binary.

    Prefers ffmpeg on PATH; falls back to the binary bundled with the
    ``imageio-ffmpeg`` package (installed as a moviepy dependency).
    """
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # pragma: no cover - environment specific
        raise RuntimeError(
            "FFmpeg not found. Install it and add it to PATH, or `pip install imageio-ffmpeg`."
        ) from e


def media_duration(path: str) -> float:
    """Duration of a media file in seconds, parsed from ffmpeg's banner."""
    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-i", path],
        capture_output=True, text=True, errors="replace",
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        raise RuntimeError(f"Could not read duration of {path}")
    h, mnt, s = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(s)
