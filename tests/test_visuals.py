"""Visual layer: cards, subtitles and a tiny end-to-end FFmpeg render (no TTS/LLM)."""

import os
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from config import reel_style as style
from config.characters import speaker_color
from core.script_model import DialogueLine
from services import visual_cards
from services.dialogue_audio import silent_preview
from services.subtitles import write_captions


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

    def test_long_layer_text_shrinks_and_wraps_instead_of_overlapping(self):
        from services.visual_cards import MIN_FONT, _font_that_fits, _wrapped_to_fit
        measure = ImageDraw.Draw(Image.new("L", (1, 1)))
        font = _font_that_fits("Transformerarchitecture", "heavy", 40, 260)
        self.assertTrue(measure.textlength("Transformerarchitecture", font=font) <= 260 or font.size <= MIN_FONT)
        font, lines = _wrapped_to_fit("focuses on the relevant parts of the text you typed in", "text", 32, 300, 2)
        self.assertLessEqual(len(lines), 2)
        self.assertTrue(all(measure.textlength(line, font=font) <= 300 for line in lines))
        self.assert_card(visual_cards.layers_card(
            ["Transformer: handles attention", "Tokens: smallest units of meaning the model reads"],
            "Model components", self.out))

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


class SubtitleTests(unittest.TestCase):
    """Two lines, five words: every caption style shows one moment per spoken word."""

    @staticmethod
    def write(captions):
        lines = [DialogueLine("otto", "neutral", "Bears eat lunch."),
                 DialogueLine("rex", "excited", "Wait, what?!")]
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(lines, os.path.join(tmp, "a.wav"))
            path = os.path.join(tmp, "s.ass")
            write_captions(audio.lines, path, captions=captions, center_y=960)
            with open(path, encoding="utf-8") as f:
                text = f.read()
        return text, [l for l in text.splitlines() if l.startswith("Dialogue:")]

    def test_karaoke_marks_the_spoken_word_in_the_speakers_colour(self):
        _, events = self.write("karaoke")
        self.assertEqual(len(events), 5)
        otto = speaker_color("otto")
        self.assertIn(f"\\1c&H00{otto[4:6]}{otto[2:4]}{otto[0:2]}".upper(), events[0].upper())
        self.assertIn("BEARS", events[0])

    def test_every_caption_style_writes_one_moment_per_word(self):
        layers_per_moment = {"box": 2, "glow": 2}
        for name, caption_style in style.CAPTION_STYLES.items():
            with self.subTest(name):
                text, events = self.write(name)
                self.assertEqual(len(events), 5 * layers_per_moment.get(caption_style.highlight, 1))
                self.assertIn(r"\pos(540,960)", events[0])
                self.assertIn(f"Style: Sub,{caption_style.font},{caption_style.size}", text)

    def test_bold_pop_shows_one_word_at_a_time(self):
        _, events = self.write("bold_pop")
        self.assertTrue(all(len(e.split("}")[-1].split()) == 1 for e in events))

    def test_tiktok_box_keeps_spaces_outside_the_box(self):
        text, events = self.write("tiktok_blast")
        self.assertIn("Style: Box,", text)
        box = [e for e in events if ",Box," in e][0]
        boxed_word = box.split(r"\1c&H00111111&}")[1].split("{")[0]
        self.assertEqual(boxed_word, "BEARS")      # no trailing space inside the box

    def test_unknown_caption_style_is_rejected(self):
        with self.assertRaises(ValueError):
            write_captions([], os.devnull, captions="comic_sans", center_y=960)


class LipSyncTests(unittest.TestCase):

    def test_letters_map_to_mouth_shapes(self):
        from services.lipsync import word_shapes
        self.assertEqual(word_shapes("map"), ["closed", "wide", "closed"])
        self.assertEqual(word_shapes("you"), ["smile", "round"])
        self.assertEqual(word_shapes("five"), ["teeth", "smile", "teeth", "smile"])
        self.assertEqual(word_shapes("this"), ["small", "smile", "small"])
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

    def test_lips_ease_between_shapes(self):
        from services.lipsync import LIPS_FOR_SHAPE, blended
        shut, wide = LIPS_FOR_SHAPE["closed"], LIPS_FOR_SHAPE["wide"]
        self.assertEqual(blended(["wide"] * 3, (1, 2, 1)), wide)
        halfway = blended(["closed", "wide", "wide"], (1, 2, 1))
        self.assertTrue(shut.open < halfway.open < wide.open)
        self.assertLess(blended(["wide"] * 3, (1, 2, 1), openness=0.6).open, wide.open)

    def test_fast_words_never_flicker(self):
        from services.lipsync import MIN_SHAPE_SECONDS, mouth_timeline
        from services.word_aligner import WordTiming
        timeline = mouth_timeline([WordTiming("abracadabra", 0.0, 0.2)])
        for spans in timeline.values():
            for a, b in spans:
                self.assertGreaterEqual(round(b - a, 6), round(MIN_SHAPE_SECONDS, 6))


class RenderTests(unittest.TestCase):

    def test_background_slice_avoids_dark_footage(self):
        import random
        import subprocess
        from services.dialogue_video import lively_start
        from services.ffmpeg_utils import ffmpeg_exe
        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "game.mp4")
            subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error",
                            "-f", "lavfi", "-i", "color=c=black:s=64x112:d=30:r=10",
                            "-f", "lavfi", "-i", "testsrc2=s=64x112:d=30:r=10",
                            "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", video], check=True)
            start = lively_start(video, duration=5, rng=random.Random(4))
        self.assertGreaterEqual(start, 30)
    """Builds and runs the real FFmpeg graph on a 3-line preview (a few seconds)."""

    def test_preview_render_produces_a_vertical_video(self):
        self._render_and_check("minecraft")

    def test_generated_theme_renders_without_footage(self):
        self._render_and_check("fractal")

    def test_split_layout_renders(self):
        self._render_and_check("minecraft", layout="split", captions="tiktok_blast")

    def test_split_layout_with_generated_theme_renders(self):
        self._render_and_check("aurora", layout="split", captions="neon")

    def test_cli_theme_list_matches_renderer(self):
        from main import AVAILABLE_THEMES
        from services.dialogue_video import available_themes
        self.assertEqual(sorted(AVAILABLE_THEMES), sorted(available_themes()))

    def test_unknown_layout_is_rejected(self):
        from services.dialogue_video import DialogueVideoRenderer
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            DialogueVideoRenderer("aurora", work_dir=tmp, layout="diagonal")

    def _render_and_check(self, theme, layout="classic", captions="karaoke"):
        from core.scene_plan import plan_lines
        from services.dialogue_video import DialogueVideoRenderer, VisualCue
        from services.ffmpeg_utils import ffmpeg_exe, media_duration
        import subprocess

        lines = [DialogueLine("rex", "confused", "What is a stack?"),
                 DialogueLine("otto", "shocked", "Last in, first out!"),
                 DialogueLine("rex", "neutral", "Like plates.")]
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(lines, os.path.join(tmp, "a.wav"))
            card = visual_cards.keypoint_card("LIFO\nPush and pop", os.path.join(tmp, "cards"))
            cues = [VisualCue(0.0, audio.duration, card)]
            out = os.path.join(tmp, "reel.mp4")
            DialogueVideoRenderer(theme, work_dir=tmp, layout=layout, captions=captions).render(
                audio, cues, "Stacks", ["rex", "otto"], out, plan_lines(lines))

            self.assertAlmostEqual(media_duration(out), audio.duration, delta=0.15)
            info = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", out], capture_output=True, text=True).stderr
            self.assertIn(f"{style.FRAME_W}x{style.FRAME_H}", info)
            self.assertIn("44100 Hz, stereo", info)


if __name__ == "__main__":
    unittest.main()
