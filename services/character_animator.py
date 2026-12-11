"""
Character stage: both characters animated for the whole reel, as one transparent video layer.

Every frame, each cast member gets a pose and a placement:

    speaking    lip-sync from the voice (lipsync.py), the line's emotion and the gesture the
                scene plan (core/scene_plan.py) gives it, steps forward to full size (punching
                in on "punch_in" scenes), bobs with the loudness of the voice, and does a quick
                shake on shocked / annoyed lines
    listening   the plan's reaction to what is being said (rolls eyes at hype, worries at
                anger...), a little smaller and further back
    always      breathing, an occasional blink, a slight sway

The frames are piped to FFmpeg as a lossless video with alpha (QuickTime Animation),
which the renderer overlays in one input instead of hundreds of sprite overlays.
"""

import bisect
import logging
import math
import os
import random
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from config import reel_style as style
from core.scene_plan import PUNCH_IN, Scene, plan_lines, reaction_of
from services import lipsync
from services.character_rig import CANVAS_H, CANVAS_W, Pose
from services.ffmpeg_utils import ffmpeg_exe
from services.figures import draw_character

log = logging.getLogger(__name__)

SHAKE_EMOTIONS = {"shocked", "annoyed"}
NODDING_REACTIONS = {"neutral", "proud"}

# Head tilt in degrees for each emotion: + leans in toward the partner, - pulls back.
HEAD_TILTS = {"confused": 8.0, "sarcastic": -6.0, "proud": -4.0, "excited": 3.0,
              "nervous": -3.0, "annoyed": -2.0, "shocked": -5.0}
CAMERA_GAZE, PARTNER_GAZE = 0.0, 1.0
# While talking, the arms go back and forth between the line's gesture and a follow-up.
FOLLOW_UP_GESTURES = {"raise": "explain", "shrug": "explain", "cross": "point",
                      "point": "explain", "explain": "point", "rest": "explain"}
EMPHASIS_LEVEL = 0.7        # loudness above which the brows jump


@dataclass(frozen=True)
class StageLayout:
    """Where the character layer sits in the frame and where each character stands."""
    top: int = 1100                     # layer's top edge in the 1080x1920 frame
    height: int = style.FRAME_H - 1100
    speaker_scale: float = 1.34
    listener_scale: float = 1.12
    feet_below_bottom: int = 60         # the bust is cut off a little below the frame
    slot_x: Tuple[int, ...] = (290, 770)   # centre of each cast member's spot (right side clears IG icons)
    solo_x: int = 520


@dataclass(frozen=True)
class Motion:
    switch_seconds: float = 0.22     # step forward / back when the speaker changes
    pop_overshoot: float = 0.06      # bounce past full size on stepping forward
    bob_px: float = 16.0             # lift at the loudest syllables
    breath_px: float = 4.0
    breath_period: float = 3.4
    sway_degrees: float = 1.6
    shake_px: float = 16.0
    shake_seconds: float = 0.45
    blink_seconds: float = 0.12
    blink_gap: Tuple[float, float] = (2.2, 5.0)
    listener_dim: float = 0.82        # listener brightness
    nod_px: float = 10.0              # speaker's head dips this far on the loudest syllables
    brow_jump_px: float = 9.0
    head_wobble_degrees: float = 2.0
    listener_nod_px: float = 6.0
    listener_nod_period: float = 1.6
    punch_scale: float = 0.12         # extra size at the start of a shocked / excited line
    punch_seconds: float = 0.6
    gesture_seconds: float = 1.3      # how long the arms hold one gesture


@dataclass
class _Line:
    scene: Scene
    start: float
    end: float          # when the next line starts (or the reel ends)
    words: list

    @property
    def speaker(self) -> str:
        return self.scene.speaker

    @property
    def emotion(self) -> str:
        return self.scene.emotion

    @property
    def index(self) -> int:
        return self.scene.index


class CharacterStage:

    def __init__(self, cast: List[str], layout: StageLayout = StageLayout(), motion: Motion = Motion()):
        self.cast = list(dict.fromkeys(cast))
        self.layout = layout
        self.motion = motion

    # ------------------------------------------------------------------

    def render(self, lines, duration: float, voice: Optional[np.ndarray], voice_sr: int, out_path: str,
               scenes: Optional[List[Scene]] = None) -> str:
        """Write the character layer (FRAME_W x layout.height, with alpha) to out_path (.mov).
        `lines` are the timed lines; `scenes` their plan (planned from the lines if not given)."""
        timeline = self._timeline(lines, scenes or plan_lines(lines), duration)
        mouths = _MouthTrack(lines, voice, voice_sr)
        loudness = _LoudnessTrack(voice, voice_sr)
        blinks = {key: _blink_times(key, duration, self.motion) for key in self.cast}
        frames = int(math.ceil(duration * style.FPS))

        encoder = self._open_encoder(out_path)
        log.info(f"Animating {len(self.cast)} character(s), {frames} frames...")
        try:
            for frame in range(frames):
                t = frame / style.FPS
                image = self._frame(t, timeline, mouths, loudness, blinks)
                encoder.stdin.write(image.tobytes())
        finally:
            encoder.stdin.close()
            encoder.wait()
        if encoder.returncode != 0:
            raise RuntimeError(f"FFmpeg failed to encode the character layer ({encoder.returncode})")
        return out_path

    def _open_encoder(self, out_path: str) -> subprocess.Popen:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{style.FRAME_W}x{self.layout.height}",
               "-r", str(style.FPS), "-i", "-",
               "-c:v", "qtrle", "-pix_fmt", "argb", out_path]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # ------------------------------------------------------------------
    # One frame
    # ------------------------------------------------------------------

    def _frame(self, t: float, timeline: List[_Line], mouths, loudness, blinks) -> Image.Image:
        canvas = Image.new("RGBA", (style.FRAME_W, self.layout.height), (0, 0, 0, 0))
        current = _line_at(timeline, t)
        previous = timeline[current.index - 1] if current and current.index > 0 else None
        speaker = current.speaker if current else None

        for key in self._drawing_order(speaker):
            pose = self._pose(key, t, current, mouths, loudness, blinks[key])
            self._place(canvas, key, pose, t, current, previous, loudness)
        return canvas

    def _drawing_order(self, speaker: Optional[str]) -> List[str]:
        """The speaker is drawn last, so they stand in front."""
        return sorted(self.cast, key=lambda member: member == speaker)

    def _pose(self, key: str, t: float, current: Optional[_Line], mouths, loudness,
              blink_times: List[float]) -> Pose:
        blinking = _is_blinking(blink_times, t, self.motion.blink_seconds)
        if current is None:
            return Pose(blinking=blinking)
        if current.speaker == key:
            return self._speaking_pose(key, t, current, mouths, loudness, blinking)
        return self._listening_pose(key, t, current, blinking)

    def _speaking_pose(self, key: str, t: float, line: _Line, mouths, loudness, blinking: bool) -> Pose:
        """Talks with the whole head: nods into loud syllables, brows jump on the loudest,
        tilts with the emotion, and turns to the camera for alternate lines."""
        level = loudness.level_at(t)
        tilt = HEAD_TILTS.get(line.emotion, 0.0) + self.motion.head_wobble_degrees * math.sin(t * 2.1)
        emphasis = max(0.0, level - EMPHASIS_LEVEL) / (1 - EMPHASIS_LEVEL)
        return Pose(
            emotion=line.emotion, mouth=mouths.shape_at(key, t), smooth_lips=mouths.lips_at(key, t, level), blinking=blinking,
            gesture=self._speaking_gesture(t, line),
            head_tilt=_rounded_to(tilt, TILT_STEP),
            head_drop=_rounded_to(self.motion.nod_px * level, DROP_STEP),
            gaze=CAMERA_GAZE if line.index % 2 == 0 else PARTNER_GAZE,
            brow_raise=_rounded_to(self.motion.brow_jump_px * emphasis, BROW_STEP),
        )

    def _speaking_gesture(self, t: float, line: _Line) -> str:
        beat = int((t - line.start) / self.motion.gesture_seconds)
        planned = line.scene.gesture
        return planned if beat % 2 == 0 else FOLLOW_UP_GESTURES[planned]

    def _listening_pose(self, key: str, t: float, line: _Line, blinking: bool) -> Pose:
        """Watches the speaker and reacts: a slow head tilt, and little nods if agreeing."""
        reaction = reaction_of(key, line.scene)
        phase = self.cast.index(key) * 1.3
        tilt = HEAD_TILTS.get(reaction, 0.0) + self.motion.head_wobble_degrees * math.sin(t * 0.9 + phase)
        nod = 0.0
        if reaction in NODDING_REACTIONS:
            nod = self.motion.listener_nod_px * max(0.0, math.sin(t * 2 * math.pi / self.motion.listener_nod_period))
        return Pose(emotion=reaction, blinking=blinking, gesture=line.scene.listener_gesture,
                    head_tilt=_rounded_to(tilt, TILT_STEP), head_drop=_rounded_to(nod, DROP_STEP),
                    gaze=PARTNER_GAZE)

    def _faces_left(self, key: str) -> bool:
        """Characters on the right are mirrored so the two face each other."""
        return len(self.cast) > 1 and self.cast.index(key) % 2 == 1

    # ------------------------------------------------------------------
    # Placement and motion
    # ------------------------------------------------------------------

    def _place(self, canvas: Image.Image, key: str, pose: Pose, t: float,
               current: Optional[_Line], previous: Optional[_Line], loudness) -> None:
        speaking = current is not None and current.speaker == key
        lift = self._breath(key, t)
        if speaking:
            lift += self.motion.bob_px * loudness.level_at(t)
        look = _SpriteLook(
            key=key, pose=pose, mirrored=self._faces_left(key),
            brightness=1.0 if speaking or len(self.cast) == 1 else self.motion.listener_dim,
            scale=_rounded_to(self._scale(key, t, current, previous) + (self._punch_in(t, current) if speaking else 0),
                              SCALE_STEP),
            sway=_rounded_to(self._sway(key, t), SWAY_STEP),
        )
        sprite = _posed_sprite(look)

        x = self._slot_x(key) - sprite.width / 2 + (self._shake(t, current) if speaking else 0)
        y = self.layout.height + self.layout.feet_below_bottom - sprite.height - lift
        canvas.alpha_composite(sprite, (int(x), int(y)))

    def _slot_x(self, key: str) -> int:
        if len(self.cast) == 1:
            return self.layout.solo_x
        return self.layout.slot_x[self.cast.index(key) % len(self.layout.slot_x)]

    def _scale(self, key: str, t: float, current: Optional[_Line], previous: Optional[_Line]) -> float:
        """Step forward (with a small bounce) when starting to speak, step back when done."""
        big, small = self.layout.speaker_scale, self.layout.listener_scale
        if len(self.cast) == 1:
            return big
        if current is None:
            return small
        was_speaking = previous is not None and previous.speaker == key
        is_speaking = current.speaker == key
        if was_speaking == is_speaking:
            return big if is_speaking else small
        progress = min(1.0, (t - current.start) / self.motion.switch_seconds)
        if is_speaking:
            bounce = self.motion.pop_overshoot * math.sin(math.pi * progress)
            return small + (big - small) * _ease_out(progress) + bounce
        return big + (small - big) * _ease_out(progress)

    def _punch_in(self, t: float, line: Optional[_Line]) -> float:
        """A quick jump toward the camera at the start of a punch-in scene, settling back."""
        if line is None or line.scene.framing != PUNCH_IN:
            return 0.0
        elapsed = t - line.start
        if elapsed > self.motion.punch_seconds:
            return 0.0
        return self.motion.punch_scale * (1 - _ease_out(elapsed / self.motion.punch_seconds))

    def _breath(self, key: str, t: float) -> float:
        phase = self.cast.index(key) * 1.7
        return self.motion.breath_px * (0.5 + 0.5 * math.sin(2 * math.pi * t / self.motion.breath_period + phase))

    def _sway(self, key: str, t: float) -> float:
        """A slow side-to-side lean in degrees, out of step between characters."""
        phase = self.cast.index(key) * 2.0
        return self.motion.sway_degrees * math.sin(t * 1.3 + phase)

    def _shake(self, t: float, line: Optional[_Line]) -> float:
        if line is None or line.emotion not in SHAKE_EMOTIONS:
            return 0.0
        elapsed = t - line.start
        if elapsed > self.motion.shake_seconds:
            return 0.0
        fade = 1 - elapsed / self.motion.shake_seconds
        return self.motion.shake_px * fade * math.sin(elapsed * 55)

    # ------------------------------------------------------------------

    @staticmethod
    def _timeline(lines, scenes: List[Scene], duration: float) -> List[_Line]:
        timeline = []
        for index, (line, scene) in enumerate(zip(lines, scenes)):
            end = lines[index + 1].start if index + 1 < len(lines) else duration
            timeline.append(_Line(scene, line.start, end, line.words))
        return timeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _line_at(timeline: List[_Line], t: float) -> Optional[_Line]:
    """The line being spoken at t; before the first line, the first one (the speaker is already on stage)."""
    if not timeline:
        return None
    starts = [line.start for line in timeline]
    index = bisect.bisect_right(starts, t) - 1
    return timeline[max(0, index)]


def _rounded_to(value: float, step: float) -> float:
    return round(value / step) * step


def _ease_out(progress: float) -> float:
    return 1 - (1 - progress) ** 3


# Scale, sway and head motion are rounded to steps too small to see, so posed sprites can be cached.
SCALE_STEP = 0.005
SWAY_STEP = 0.2
TILT_STEP = 0.5
DROP_STEP = 1.0
BROW_STEP = 3.0


@dataclass(frozen=True)
class _SpriteLook:
    key: str
    pose: Pose
    mirrored: bool
    brightness: float
    scale: float
    sway: float          # degrees, rotating about the bottom centre


@lru_cache(maxsize=128)
def _posed_sprite(look: _SpriteLook) -> Image.Image:
    """The character drawn in `look`: scaled and swayed in one resampling pass, dimmed if listening."""
    sprite = draw_character(look.key, look.pose, mirrored=look.mirrored)
    if look.brightness < 1.0:
        sprite = _dimmed(sprite, look.brightness)
    width, height = int(CANVAS_W * look.scale), int(CANVAS_H * look.scale)
    return sprite.transform((width, height), Image.AFFINE, _scale_and_rotate(look.scale, look.sway, width, height),
                            resample=Image.BILINEAR)


def _scale_and_rotate(scale: float, degrees: float, width: int, height: int) -> Tuple[float, ...]:
    """Affine coefficients mapping each output pixel back to the source sprite:
    rotate by `degrees` about the bottom centre, then undo the scale."""
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    pivot_x, pivot_y = width / 2, height
    a, b = cos / scale, sin / scale
    d, e = -sin / scale, cos / scale
    c = CANVAS_W / 2 - a * pivot_x - b * pivot_y
    f = CANVAS_H - d * pivot_x - e * pivot_y
    return a, b, c, d, e, f


def _dimmed(sprite: Image.Image, brightness: float) -> Image.Image:
    pixels = np.asarray(sprite).copy()
    pixels[..., :3] = (pixels[..., :3] * brightness).astype(np.uint8)
    return Image.fromarray(pixels)


def _blink_times(key: str, duration: float, motion: Motion) -> List[float]:
    """Blink start times: random but repeatable for each character."""
    rng = random.Random(key)
    times, t = [], rng.uniform(0.5, 2.0)
    while t < duration:
        times.append(t)
        t += rng.uniform(*motion.blink_gap)
    return times


def _is_blinking(blink_times: List[float], t: float, blink_seconds: float) -> bool:
    index = bisect.bisect_right(blink_times, t) - 1
    return index >= 0 and t - blink_times[index] < blink_seconds


LIPS_LEAD_SECONDS = 0.05
QUIET_OPENNESS = 0.6            # how far the mouth opens on a whisper, compared with a shout
LIPS_EASE_FRAMES, LIPS_EASE_WEIGHTS = (-1, 0, 1), (1, 2, 1)


class _MouthTrack:
    """Mouth shape of each speaker at any time, from lipsync's audio-driven timelines."""

    def __init__(self, lines, voice: Optional[np.ndarray], voice_sr: int):
        self._spans: Dict[str, List[Tuple[float, float, str]]] = {}
        for line in lines:
            timeline = (lipsync.mouth_timeline(line.words) if voice is None
                        else lipsync.mouth_timeline_from_audio(line.words, voice, voice_sr))
            spans = self._spans.setdefault(line.speaker, [])
            for shape, windows in timeline.items():
                spans.extend((start, end, shape) for start, end in windows)
        for spans in self._spans.values():
            spans.sort()
        self._starts = {key: [span[0] for span in spans] for key, spans in self._spans.items()}

    def shape_at(self, key: str, t: float) -> str:
        spans = self._spans.get(key, [])
        index = bisect.bisect_right(self._starts.get(key, []), t) - 1
        if index >= 0 and spans[index][0] <= t < spans[index][1]:
            return spans[index][2]
        return "closed"

    def lips_at(self, key: str, t: float, loudness: float) -> lipsync.Lips:
        """The mouth easing from one shape into the next, a moment ahead of the sound as in real
        speech, and opening less on quiet syllables."""
        ahead = t + LIPS_LEAD_SECONDS
        shapes = [self.shape_at(key, ahead + offset / style.FPS) for offset in LIPS_EASE_FRAMES]
        return lipsync.blended(shapes, LIPS_EASE_WEIGHTS, openness=QUIET_OPENNESS + (1 - QUIET_OPENNESS) * loudness)


class _LoudnessTrack:
    """The voice's loudness per video frame, 0 (silence) to 1 (its loud syllables), smoothed."""

    def __init__(self, voice: Optional[np.ndarray], voice_sr: int):
        self._levels = np.zeros(1)
        if voice is None or len(voice) == 0:
            return
        hop = max(1, voice_sr // style.FPS)
        count = len(voice) // hop
        rms = np.sqrt(np.mean(np.asarray(voice[:count * hop], dtype=np.float32).reshape(count, hop) ** 2, axis=1))
        loud = float(np.percentile(rms, 95)) if count else 0.0
        if loud < 1e-6:
            return
        levels = np.clip(rms / loud, 0, 1)
        kernel = np.array([0.25, 0.5, 0.25])
        self._levels = np.convolve(levels, kernel, mode="same")

    def level_at(self, t: float) -> float:
        frame = int(t * style.FPS)
        return float(self._levels[frame]) if 0 <= frame < len(self._levels) else 0.0
