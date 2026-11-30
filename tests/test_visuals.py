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

    def test_mouth_flaps_only_during_words(self):
        from services.dialogue_video import _mouth_open
        from services.word_aligner import WordTiming
        expr = _mouth_open([WordTiming("hello", 1.0, 1.6)])
        during = [self.evaluate(expr, 1.0 + k * 0.02) for k in range(1, 30)]
        self.assertIn(1.0, during)                     # opens...
        self.assertIn(0.0, during)                     # ...and closes again within the word
        self.assertEqual(self.evaluate(expr, 2.0), 0.0)  # closed in the pause

    def test_open_mouth_sprite_matches_closed_sprite(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            avatar = "public/media/avatars/dwight.png"
            closed = visual_cards.speaker_sprite(avatar, True, tmp)
            opened = visual_cards.speaker_sprite(avatar, True, tmp, style.MOUTHS["dwight"])
            with Image.open(closed) as a, Image.open(opened) as b:
                self.assertEqual(a.size, b.size)          # overlays line up exactly
                self.assertNotEqual(a.tobytes(), b.tobytes())

    def test_no_words_means_no_motion(self):
        from services.dialogue_video import _talk_motion
        self.assertEqual(_talk_motion([]), "0")


class RenderTests(unittest.TestCase):
    """Builds and runs the real FFmpeg graph on a 3-line preview (a few seconds)."""

    def test_preview_render_produces_a_vertical_video(self):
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
            DialogueVideoRenderer("minecraft", work_dir=tmp).render(audio, cues, "Stacks", ["michael", "dwight"], out)

            self.assertAlmostEqual(media_duration(out), audio.duration, delta=0.15)
            info = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", out], capture_output=True, text=True).stderr
            self.assertIn(f"{style.FRAME_W}x{style.FRAME_H}", info)
            self.assertIn("44100 Hz, stereo", info)


if __name__ == "__main__":
    unittest.main()
