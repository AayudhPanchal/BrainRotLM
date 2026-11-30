"""
Dialogue reel renderer — one FFmpeg pass.

Layout (1080x1920):
  ┌──────────────────────┐
  │   visual card (top)  │  image / code, drops in when its line starts
  │                      │
  │   karaoke subtitles  │  active word pops in the speaker's colour
  │                      │
  │ [speaker]  [speaker] │  only the current speaker is shown, alternating
  └──────────────────────┘  sides, sliding up and bobbing while they talk
"""

import os
import random
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional

from services.ffmpeg_utils import ffmpeg_exe, media_duration

FRAME_W, FRAME_H, FPS = 1080, 1920, 30

VIDEO_DIR = os.path.join("public", "media", "videos")
THEME_FILES = {
    "minecraft": ["minecraft.mp4"],
    "subway_surfers": ["subway_surfers.mp4", "surfers.mp4"],
}
AVATAR_DIR = os.path.join("public", "media", "avatars")

# Subtitle highlight colour per character (RGB hex).
SPEAKER_COLORS = {
    "michael": "4FC3F7",
    "dwight": "FFD54F",
    "jim": "81C784",
    "creed": "FF8A80",
}

CARD_TOP = 110          # y of the visual card
SUB_Y = 1110            # subtitle centre line
AVATAR_W = 560          # on-screen avatar width
WORDS_PER_CHUNK = 3


@dataclass
class VisualCue:
    start: float
    end: float
    path: str


def _ass_color(rgb_hex: str, alpha: str = "00") -> str:
    r, g, b = rgb_hex[0:2], rgb_hex[2:4], rgb_hex[4:6]
    return f"&H{alpha}{b}{g}{r}".upper()


def _ass_ts(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(word: str) -> str:
    return word.replace("\\", "").replace("{", "(").replace("}", ")")


def resolve_theme(theme: str) -> str:
    for name in THEME_FILES.get(theme, [f"{theme}.mp4"]):
        path = os.path.join(VIDEO_DIR, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"No background video for theme '{theme}' in {VIDEO_DIR}")


class DialogueVideoRenderer:

    def __init__(self, theme: str = "minecraft", work_dir: str = "temp_files"):
        self.background = resolve_theme(theme)
        self.work_dir = os.path.abspath(work_dir)
        os.makedirs(self.work_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Subtitles
    # ------------------------------------------------------------------

    def write_subtitles(self, lines, path: str) -> None:
        """Word-pop karaoke: chunks of ~3 words, the spoken word highlighted."""
        header = [
            "[Script Info]",
            "ScriptType: v4.00+",
            "WrapStyle: 1",
            "ScaledBorderAndShadow: yes",
            f"PlayResX: {FRAME_W}",
            f"PlayResY: {FRAME_H}",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Sub,Arial Black,80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,"
            "-1,0,0,0,100,100,1,0,1,7,3,5,60,60,0,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
        events = []
        for li, line in enumerate(lines):
            words = line.words
            if not words:
                continue
            color = _ass_color(SPEAKER_COLORS.get(line.speaker, "FFE14D"))
            next_line_start = lines[li + 1].start if li + 1 < len(lines) else line.end + 0.5

            # Chunk, breaking early after punctuation so phrases read naturally.
            chunks, cur = [], []
            for w in words:
                cur.append(w)
                if len(cur) >= WORDS_PER_CHUNK or w.word[-1:] in ".?!,":
                    chunks.append(cur)
                    cur = []
            if cur:
                chunks.append(cur)

            for ci, chunk in enumerate(chunks):
                chunk_end = chunks[ci + 1][0].start if ci + 1 < len(chunks) else min(line.end + 0.15, next_line_start)
                for wi, w in enumerate(chunk):
                    start = w.start
                    end = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
                    if end - start < 0.02:
                        continue
                    parts = []
                    for k, other in enumerate(chunk):
                        txt = _ass_escape(other.word.upper())
                        if k == wi:
                            pop = r"\fscx118\fscy118\t(0,90,\fscx108\fscy108)"
                            parts.append(f"{{\\1c{color}{pop}}}{txt}{{\\r}}")
                        else:
                            parts.append(txt)
                    pos = f"{{\\pos({FRAME_W // 2},{SUB_Y})}}"
                    events.append(
                        f"Dialogue: 0,{_ass_ts(start)},{_ass_ts(end)},Sub,,0,0,0,,{pos}{' '.join(parts)}"
                    )
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(header + events) + "\n")

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(self, audio_path: str, duration: float, lines, visuals: List[VisualCue],
               output_path: str, cast: List[str]) -> str:
        """Compose background + visual cards + speaker avatars + subtitles + audio."""
        bg_len = media_duration(self.background)
        clip_len = duration + 0.5
        start = random.uniform(0, max(0.0, bg_len - clip_len - 1))

        sub_path = os.path.join(self.work_dir, "dialogue_subs.ass")
        self.write_subtitles(lines, sub_path)

        inputs = ["-ss", f"{start:.2f}", "-t", f"{clip_len:.2f}", "-i", os.path.abspath(self.background),
                  "-i", os.path.abspath(audio_path)]
        n_in = 2
        f: List[str] = [
            f"[0:v]crop=ih*9/16:ih,scale={FRAME_W}:{FRAME_H}:flags=lanczos,setsar=1,fps={FPS},"
            f"eq=brightness=-0.04:saturation=1.1[bg]"
        ]
        chain = "[bg]"
        ov = 0

        # --- visual cards: drop in from above with ease-out ---
        for vc in visuals:
            inputs += ["-i", os.path.abspath(vc.path)]
            s, e = f"{vc.start:.3f}", f"{vc.end:.3f}"
            d = "0.35"
            y = f"if(lt(t-{s},{d}),{CARD_TOP}-pow(1-(t-{s})/{d},3)*(h+{CARD_TOP}),{CARD_TOP})"
            f.append(
                f"{chain}[{n_in}:v]overlay=x='(W-w)/2':y='{y}':enable='between(t,{s},{e})'[o{ov}]"
            )
            chain = f"[o{ov}]"
            ov += 1
            n_in += 1

        # --- avatars: one input per speaker, split per line ---
        speaking: Dict[str, List[int]] = {}
        for i, line in enumerate(lines):
            speaking.setdefault(line.speaker, []).append(i)
        side = {c: ("left" if k % 2 == 0 else "right") for k, c in enumerate(cast)}
        for speaker, idxs in speaking.items():
            avatar = os.path.join(AVATAR_DIR, f"{speaker}.png")
            if not os.path.isfile(avatar):
                print(f"  [Render] No avatar for {speaker}, skipping")
                continue
            inputs += ["-i", os.path.abspath(avatar)]
            flip = ",hflip" if side.get(speaker) == "right" else ""
            outs = "".join(f"[a_{speaker}_{j}]" for j in range(len(idxs)))
            f.append(f"[{n_in}:v]scale={AVATAR_W}:-1{flip},split={len(idxs)}{outs}")
            n_in += 1
            for j, li in enumerate(idxs):
                line = lines[li]
                s = f"{line.start:.3f}"
                e = f"{(lines[li + 1].start if li + 1 < len(lines) else duration):.3f}"
                x = "40" if side.get(speaker) == "left" else "W-w-40"
                # slide up over 0.18s, then a gentle "talking" bob until the line ends
                y = (f"if(lt(t-{s},0.18),H-h+(1-(t-{s})/0.18)*h*0.7,"
                     f"H-h+if(lt(t,{line.end:.3f}),10*abs(sin((t-{s})*6.5)),0))")
                f.append(
                    f"{chain}[a_{speaker}_{j}]overlay=x='{x}':y='{y}':enable='between(t,{s},{e})'[o{ov}]"
                )
                chain = f"[o{ov}]"
                ov += 1

        f.append(f"{chain}ass=dialogue_subs.ass[vout]")

        graph_path = os.path.join(self.work_dir, "dialogue_graph.txt")
        with open(graph_path, "w", encoding="utf-8") as fh:
            fh.write(";\n".join(f))

        out_abs = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        cmd = [
            ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-stats",
            *inputs,
            "-filter_complex_script", graph_path,
            "-map", "[vout]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-t", f"{duration:.3f}", "-movflags", "+faststart",
            out_abs,
        ]
        print(f"  Rendering {duration:.1f}s reel ({len(visuals)} visuals, {len(lines)} lines)...")
        # cwd=work_dir so the ass filter can use a relative path (no Windows drive-letter escaping).
        subprocess.run(cmd, check=True, cwd=self.work_dir)
        return out_abs
