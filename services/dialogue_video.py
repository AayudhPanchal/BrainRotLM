"""
Dialogue reel renderer — composes everything in a single FFmpeg pass.

Video layers (bottom -> top):
    gameplay background  ->  visual cards  ->  title header  ->  speaker sprite  ->  subtitles
Audio:
    dialogue voice  +  whoosh on each card  +  optional music (ducked under speech)

Layout, colours and motion constants live in config/reel_style.py.
"""

import logging
import os
import random
import subprocess
from dataclasses import dataclass
from typing import List

from config import reel_style as style
from services import lipsync, sound_fx, visual_cards
from services.ffmpeg_utils import ffmpeg_exe, media_duration
from services.subtitles import write_karaoke_ass

log = logging.getLogger(__name__)

VIDEO_DIR = os.path.join("public", "media", "videos")
AVATAR_DIR = os.path.join("public", "media", "avatars")
THEME_FILES = {
    "minecraft": ["minecraft.mp4"],
    "subway_surfers": ["subway_surfers.mp4", "surfers.mp4"],
}


@dataclass
class VisualCue:
    start: float
    end: float
    path: str
    animate: bool = True   # False = swap in place (e.g. moving a code highlight)


def resolve_theme(theme: str) -> str:
    for name in THEME_FILES.get(theme, [f"{theme}.mp4"]):
        path = os.path.join(VIDEO_DIR, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"No background video for theme '{theme}' in {VIDEO_DIR}")


def _ease_out(progress: str) -> str:
    """FFmpeg expression: remaining-distance factor of a cubic ease-out (1 -> 0)."""
    return f"pow(1-min(1,{progress}),3)"


def _talk_motion(words) -> str:
    """Head motion synced to speech: one small hop per spoken word, still in the pauses.

    For each word [a, b]: lift = TALK_BOB_PX * sin(pi * (t - a) / (b - a)) while t is
    inside the word, else 0. Summed over the line's words (they don't overlap).
    """
    terms = []
    for w in words:
        a, b = w.start, max(w.end, w.start + 0.08)
        terms.append(f"between(t,{a:.3f},{b:.3f})*sin(PI*(t-{a:.3f})/{b - a:.3f})")
    if not terms:
        return "0"
    return f"{style.TALK_BOB_PX}*({'+'.join(terms)})"


class _FilterGraph:
    """Collects FFmpeg inputs and filter_complex statements."""

    def __init__(self):
        self.input_args: List[str] = []
        self.statements: List[str] = []
        self._count = 0

    def add_input(self, path: str, *options: str) -> int:
        self.input_args += [*options, "-i", os.path.abspath(path)]
        self._count += 1
        return self._count - 1

    def add(self, statement: str) -> None:
        self.statements.append(statement)


class DialogueVideoRenderer:

    def __init__(self, theme: str = "minecraft", work_dir: str = "temp_files"):
        self.background = resolve_theme(theme)
        self.work_dir = os.path.abspath(work_dir)
        self.asset_dir = os.path.join(self.work_dir, "cards")
        os.makedirs(self.asset_dir, exist_ok=True)

    def render(self, audio, visuals: List[VisualCue], title: str, cast: List[str], output_path: str) -> str:
        """audio: DialogueAudio (path, duration, lines with word timings)."""
        g = _FilterGraph()
        duration = audio.duration

        # Input 0: random slice of gameplay. Input 1: dialogue voice.
        start = random.uniform(0, max(0.0, media_duration(self.background) - duration - 2))
        g.add_input(self.background, "-ss", f"{start:.2f}", "-t", f"{duration + 0.5:.2f}")
        g.add_input(audio.path)

        video = self._background(g)
        video = self._cards(g, video, visuals)
        video = self._title(g, video, title)
        video = self._speakers(g, video, audio.lines, cast, duration)
        write_karaoke_ass(audio.lines, os.path.join(self.work_dir, "subs.ass"))
        g.add(f"{video}ass=subs.ass[vout]")
        self._audio(g, visuals)

        return self._run(g, duration, output_path, len(visuals), len(audio.lines))

    # ------------------------------------------------------------------
    # Video layers
    # ------------------------------------------------------------------

    def _background(self, g: _FilterGraph) -> str:
        g.add(
            f"[0:v]crop=ih*9/16:ih,{style.BACKGROUND_CLEANUP},"
            f"scale={style.FRAME_W}:{style.FRAME_H}:flags=lanczos,{style.BACKGROUND_SHARPEN},setsar=1,"
            f"fps={style.FPS},eq=brightness=-0.05:saturation=1.15[bg]"
        )
        return "[bg]"

    def _cards(self, g: _FilterGraph, video: str, visuals: List[VisualCue]) -> str:
        """Cards swipe in from the right (or swap in place) and stay until the next one."""
        for i, cue in enumerate(visuals):
            idx = g.add_input(cue.path)
            s, e = f"{cue.start:.3f}", f"{cue.end:.3f}"
            x = "(W-w)/2"
            if cue.animate:
                x += f"+{_ease_out(f'(t-{s})/{style.CARD_SLIDE_SECONDS}')}*W"
            g.add(f"{video}[{idx}:v]overlay=x='{x}':y={style.CARD_TOP}:enable='between(t,{s},{e})'[card{i}]")
            video = f"[card{i}]"
        return video

    def _title(self, g: _FilterGraph, video: str, title: str) -> str:
        """Header pill drops in during the first 0.4s and stays for the whole reel."""
        if not title:
            return video
        idx = g.add_input(visual_cards.title_pill(title, self.asset_dir))
        rest = f"{style.HEADER_CENTER_Y}-h/2"
        y = f"{rest}-{_ease_out('t/0.4')}*({rest}+h)"
        g.add(f"{video}[{idx}:v]overlay=x='(W-w)/2':y='{y}'[titled]")
        return "[titled]"

    def _speakers(self, g: _FilterGraph, video: str, lines, cast: List[str], duration: float) -> str:
        """Only the current speaker is on screen; cast members alternate sides."""
        side = {name: ("left" if k % 2 == 0 else "right") for k, name in enumerate(cast)}

        for name in dict.fromkeys(line.speaker for line in lines):
            my_side = side.get(name, "left")
            avatar = os.path.join(AVATAR_DIR, f"{name}.png")
            flip = my_side == "right"
            sprite = visual_cards.speaker_sprite(avatar, flip=flip, out_dir=self.asset_dir)
            if not sprite:
                continue
            my_lines = [i for i, line in enumerate(lines) if line.speaker == name]
            labels = self._split_input(g, sprite, f"{name}c", len(my_lines))
            mouth = style.MOUTHS.get(name)
            timelines = {li: lipsync.mouth_timeline(lines[li].words) for li in my_lines} if mouth else {}
            # One sprite per mouth shape, split once per line that actually uses it
            # (FFmpeg rejects split outputs that are never consumed).
            mouth_labels = {}
            for shape in lipsync.SHAPES if mouth else ():
                users = [li for li in my_lines if timelines[li][shape]]
                if users:
                    path = visual_cards.speaker_sprite(avatar, flip, self.asset_dir, mouth, shape)
                    mouth_labels[shape] = dict(zip(users, self._split_input(g, path, f"{name}{shape}", len(users))))

            margin = style.SPRITE_SIDE_MARGIN[my_side]
            for label, li in zip(labels, my_lines):
                line = lines[li]
                s = f"{line.start:.3f}"
                e = f"{(lines[li + 1].start if li + 1 < len(lines) else duration):.3f}"

                x = str(margin) if my_side == "left" else f"W-w-{margin}"
                if line.emotion in style.SHAKE_EMOTIONS:
                    x += f"+if(lt(t-{s},0.4),14*sin((t-{s})*55)*(1-(t-{s})/0.4),0)"

                slide_up = f"{_ease_out(f'(t-{s})/{style.SPRITE_SLIDE_SECONDS}')}*h*0.6"
                y = f"{style.SPRITE_BOTTOM}-h+{slide_up}-({_talk_motion(line.words)})"

                g.add(f"{video}{label}overlay=x='{x}':y='{y}':enable='between(t,{s},{e})'[sp{li}]")
                video = f"[sp{li}]"
                for shape, spans in timelines.get(li, {}).items():
                    if not spans:
                        continue
                    sprite_label = mouth_labels[shape][li]
                    enable = lipsync.enable_expression(spans)
                    g.add(f"{video}{sprite_label}overlay=x='{x}':y='{y}':enable='{enable}'[m{shape}{li}]")
                    video = f"[m{shape}{li}]"
        return video

    @staticmethod
    def _split_input(g: _FilterGraph, path: str, prefix: str, copies: int) -> List[str]:
        """Add a still image input and split it into `copies` labelled streams."""
        idx = g.add_input(path)
        labels = [f"[{prefix}{j}]" for j in range(copies)]
        g.add(f"[{idx}:v]split={copies}{''.join(labels)}")
        return labels

    # ------------------------------------------------------------------
    # Audio
    # ------------------------------------------------------------------

    def _audio(self, g: _FilterGraph, visuals: List[VisualCue]) -> None:
        stereo = "aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo"
        music = sound_fx.pick_music()
        mix = ["[voice]"]

        g.add(f"[1:a]{stereo},asplit=2[voice][voicekey]" if music else f"[1:a]{stereo}[voice]")

        swipes = [c for c in visuals if c.animate]
        if swipes:
            idx = g.add_input(sound_fx.whoosh(self.asset_dir))
            copies = [f"[wh{i}]" for i in range(len(swipes))]
            g.add(f"[{idx}:a]{stereo},volume={style.SFX_VOLUME},asplit={len(copies)}{''.join(copies)}")
            for i, cue in enumerate(swipes):
                ms = max(0, int((cue.start - 0.08) * 1000))
                g.add(f"[wh{i}]adelay={ms}:all=1[whd{i}]")
            g.add(f"{''.join(f'[whd{i}]' for i in range(len(swipes)))}amix=inputs={len(swipes)}:normalize=0[sfx]")
            mix.append("[sfx]")

        if music:
            log.info(f"Music: {os.path.basename(music)}")
            idx = g.add_input(music, "-stream_loop", "-1")
            g.add(f"[{idx}:a]{stereo},volume={style.MUSIC_VOLUME}[musicraw]")
            # Duck the music whenever someone is talking.
            g.add("[musicraw][voicekey]sidechaincompress=threshold=0.02:ratio=8:attack=15:release=350[music]")
            mix.append("[music]")

        g.add(f"{''.join(mix)}amix=inputs={len(mix)}:normalize=0:duration=first,"
              f"loudnorm=I={style.LOUDNESS_LUFS}:TP=-1.5:LRA=11,aresample=44100[aout]")

    # ------------------------------------------------------------------

    def _run(self, g: _FilterGraph, duration: float, output_path: str, n_visuals: int, n_lines: int) -> str:
        graph_path = os.path.join(self.work_dir, "filter_graph.txt")
        with open(graph_path, "w", encoding="utf-8") as f:
            f.write(";\n".join(g.statements))

        out = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        cmd = [
            ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-stats",
            *g.input_args,
            "-filter_complex_script", graph_path,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-r", str(style.FPS),
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.3f}", "-movflags", "+faststart",
            out,
        ]
        log.info(f"Rendering {duration:.1f}s reel ({n_visuals} visuals, {n_lines} lines)...")
        # cwd=work_dir lets the ass filter use a relative path (avoids Windows drive-letter escaping).
        subprocess.run(cmd, check=True, cwd=self.work_dir)
        return out
