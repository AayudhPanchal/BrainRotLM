"""Visual layer: cards, subtitles and a tiny end-to-end FFmpeg render (no TTS/LLM)."""

import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from config import reel_style as style
from core.script_model import DialogueLine
from services import visual_cards
from services.dialogue_audio import silent_preview
from services.subtitles import write_karaoke_ass


class CardTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def assert_card(self, path):
        self.assertTrue(path and os.path.isfile(path))
        with Image.open(path) as f:
            img = f.copy()
        self.assertEqual(img.mode, "RGBA")
        self.assertEqual(img.width, style.CARD_W)
        self.assertLessEqual(img.height, style.CARD_MAX_H)
        return img

    def test_code_card_with_highlight(self):
        code = "def f(x):\n    y = x * 2\n    return y"
        plain = self.assert_card(visual_cards.code_card(code, "python", self.out))
        lit = self.assert_card(visual_cards.code_card(code, "python", self.out, [2]))
        self.assertNotEqual(plain.tobytes(), lit.tobytes())

    def test_keypoint_card(self):
        self.assert_card(visual_cards.keypoint_card("O(n) time\nOne pass\nNo extra space", self.out))

    def test_flow_card_fits_six_steps(self):
        steps = [f"Step number {i} does a thing" for i in range(1, 7)]
        self.assert_card(visual_cards.flow_card(steps, "Pipeline", self.out))

    def test_layers_card_fits_six_levels(self):
        levels = [f"Level {i}: detail number {i}" for i in range(1, 7)]
        self.assert_card(visual_cards.layers_card(levels, "Hierarchy", self.out))

    def test_image_card_never_crops_tall_images(self):
        src = os.path.join(self.out, "tall.png")
        Image.new("RGB", (300, 1200), (200, 30, 30)).save(src)
        self.assert_card(visual_cards.image_card(src, "A caption", self.out))

    def test_cards_are_cached_by_content(self):
        a = visual_cards.keypoint_card("Same text", self.out)
        b = visual_cards.keypoint_card("Same text", self.out)
        c = visual_cards.keypoint_card("Other text", self.out)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_speaker_sprite_is_trimmed_and_mirrored(self):
        avatar = os.path.join(self.out, "a.png")
        img = Image.new("RGBA", (500, 500), (0, 0, 0, 0))
        img.paste((255, 0, 0, 255), (50, 100, 200, 500))  # opaque block on the left
        img.save(avatar)
        with Image.open(visual_cards.speaker_sprite(avatar, flip=True, out_dir=self.out)) as f:
            sprite = f.copy()
        alpha = np.array(sprite)[:, :, 3]
        self.assertGreater(alpha[:, -1].max(), 0)        # mirrored: content touches the right edge
        self.assertEqual(sprite.getbbox(), (0, 0, *sprite.size))


class SubtitleTests(unittest.TestCase):

    def test_one_event_per_word_with_speaker_colour(self):
        lines = [DialogueLine("dwight", "neutral", "Bears eat beets."),
                 DialogueLine("michael", "excited", "Wait, what?!")]
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(lines, os.path.join(tmp, "a.wav"))
            path = os.path.join(tmp, "s.ass")
            write_karaoke_ass(audio.lines, path)
            with open(path, encoding="utf-8") as f:
                events = [l for l in f if l.startswith("Dialogue:")]
        self.assertEqual(len(events), 5)
        dwight = style.SPEAKER_COLORS["dwight"]
        self.assertIn(f"\\1c&H00{dwight[4:6]}{dwight[2:4]}{dwight[0:2]}".upper(), events[0].upper())
        self.assertIn("BEARS", events[0])


class TalkMotionTests(unittest.TestCase):
    """The speaker's head lifts during words and is still in pauses."""

    @staticmethod
    def evaluate(expr: str, t: float) -> float:
        import math
        env = {"between": lambda x, a, b: 1.0 if a <= x <= b else 0.0, "gt": lambda a, b: 1.0 if a > b else 0.0,
               "sin": math.sin, "PI": math.pi, "t": t}
        return eval(expr, {"__builtins__": {}}, env)

    def test_motion_follows_word_timings(self):
        from services.dialogue_video import _talk_motion
        from services.word_aligner import WordTiming
        expr = _talk_motion([WordTiming("hello", 1.0, 1.4), WordTiming("world", 2.0, 2.5)])
        self.assertAlmostEqual(self.evaluate(expr, 1.2), style.TALK_BOB_PX, places=3)   # mid-word peak
        self.assertEqual(self.evaluate(expr, 1.7), 0.0)                                 # pause: still
        self.assertGreater(self.evaluate(expr, 2.1), 0.0)
        self.assertEqual(self.evaluate(expr, 3.0), 0.0)                                 # after the line

    def test_mouth_shape_sprites_line_up_with_the_closed_sprite(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            avatar = "public/media/avatars/dwight.png"
            closed = visual_cards.speaker_sprite(avatar, True, tmp)
            frames = {}
            for shape in ("small", "wide", "round"):
                path = visual_cards.speaker_sprite(avatar, True, tmp, style.MOUTHS["dwight"], shape)
                with Image.open(closed) as a, Image.open(path) as b:
                    self.assertEqual(a.size, b.size)          # overlays line up exactly
                    frames[shape] = b.tobytes()
                    self.assertNotEqual(a.tobytes(), frames[shape])
            self.assertEqual(len(set(frames.values())), 3)    # three distinct shapes


class LipSyncTests(unittest.TestCase):

    def test_letters_map_to_mouth_shapes(self):
        from services.lipsync import word_shapes
        self.assertEqual(word_shapes("map"), ["closed", "wide", "closed"])
        self.assertEqual(word_shapes("you"), ["small", "round"])
        self.assertEqual(word_shapes("---"), ["small"])

    def test_timeline_covers_words_and_leaves_pauses_closed(self):
        from services.lipsync import mouth_timeline
        from services.word_aligner import WordTiming
        timeline = mouth_timeline([WordTiming("hello", 1.0, 1.5), WordTiming("moon", 2.0, 2.4)])
        spans = sorted(span for shape_spans in timeline.values() for span in shape_spans)
        self.assertGreaterEqual(spans[0][0], 1.0)
        self.assertTrue(all(not (1.5 < a < 2.0) for a, _ in spans))   # nothing open in the pause
        self.assertTrue(any(a >= 2.0 for a, _ in timeline["round"]))  # "moon" rounds the lips

    def test_audio_drives_openness(self):
        import numpy as np
        from services.lipsync import mouth_timeline_from_audio
        from services.word_aligner import WordTiming
        sr = 24000
        t = np.arange(int(sr * 1.0)) / sr
        voice = np.zeros(int(sr * 1.0), dtype=np.float32)
        voice[int(sr * 0.1):int(sr * 0.4)] = 0.5 * np.sin(2 * np.pi * 200 * t[:int(sr * 0.3)])    # loud
        voice[int(sr * 0.4):int(sr * 0.6)] = 0.0                                               # gap inside the word
        voice[int(sr * 0.6):int(sr * 0.9)] = 0.15 * np.sin(2 * np.pi * 200 * t[:int(sr * 0.3)])   # quieter
        timeline = mouth_timeline_from_audio([WordTiming("hahaha", 0.1, 0.9)], voice, sr)
        opened = lambda shape, a, b: any(s < b and e > a for s, e in timeline[shape])
        self.assertTrue(opened("wide", 0.15, 0.35))            # loud -> wide
        self.assertFalse(any(opened(s, 0.45, 0.55) for s in timeline))   # silence -> closed
        self.assertTrue(opened("small", 0.65, 0.85))           # quieter -> small

    def test_silent_preview_audio_falls_back_to_letters(self):
        import numpy as np
        from services.lipsync import mouth_timeline, mouth_timeline_from_audio
        from services.word_aligner import WordTiming
        words = [WordTiming("hello", 0.1, 0.6)]
        self.assertEqual(mouth_timeline_from_audio(words, np.zeros(24000, dtype=np.float32), 24000),
                         mouth_timeline(words))

    def test_fast_words_never_flicker(self):
        from services.lipsync import MIN_SHAPE_SECONDS, mouth_timeline
        from services.word_aligner import WordTiming
        timeline = mouth_timeline([WordTiming("abracadabra", 0.0, 0.2)])
        for spans in timeline.values():
            for a, b in spans:
                self.assertGreaterEqual(round(b - a, 6), round(MIN_SHAPE_SECONDS, 6))

    def test_no_words_means_no_motion(self):
        from services.dialogue_video import _talk_motion
        self.assertEqual(_talk_motion([]), "0")


class RenderTests(unittest.TestCase):
    """Builds and runs the real FFmpeg graph on a 3-line preview (a few seconds)."""

    def test_preview_render_produces_a_vertical_video(self):
        self._render_and_check("minecraft")

    def test_generated_theme_renders_without_footage(self):
        self._render_and_check("fractal")

    def test_cli_theme_list_matches_renderer(self):
        from main import AVAILABLE_THEMES
        from services.dialogue_video import available_themes
        self.assertEqual(sorted(AVAILABLE_THEMES), sorted(available_themes()))

    def _render_and_check(self, theme):
        from services.dialogue_video import DialogueVideoRenderer, VisualCue
        from services.ffmpeg_utils import ffmpeg_exe, media_duration
        import subprocess

        lines = [DialogueLine("michael", "confused", "What is a stack?"),
                 DialogueLine("dwight", "shocked", "Last in, first out!"),
                 DialogueLine("michael", "neutral", "Like plates.")]
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(lines, os.path.join(tmp, "a.wav"))
            card = visual_cards.keypoint_card("LIFO\nPush and pop", os.path.join(tmp, "cards"))
            cues = [VisualCue(0.0, audio.duration, card)]
            out = os.path.join(tmp, "reel.mp4")
            DialogueVideoRenderer(theme, work_dir=tmp).render(audio, cues, "Stacks", ["michael", "dwight"], out)

            self.assertAlmostEqual(media_duration(out), audio.duration, delta=0.15)
            info = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", out], capture_output=True, text=True).stderr
            self.assertIn(f"{style.FRAME_W}x{style.FRAME_H}", info)
            self.assertIn("44100 Hz, stereo", info)


if __name__ == "__main__":
    unittest.main()
