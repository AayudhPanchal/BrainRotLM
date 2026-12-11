"""Drawn figures (the Stone Head and the seagull), their stage, and silent beats."""

import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from config.characters import character
from core.dialogue_pipeline import Card, DialogueReelPipeline, closing_stare, layout_for
from core.scene_plan import CLOSE_UP, SILENT_BEAT_SECONDS, plan_lines
from core.script_model import DialogueLine, visual_markup
from core.script_parser import parse_visual_tag
from services.character_rig import CANVAS_H, CANVAS_W, EXPRESSIONS, GESTURES, MOUTH_SHAPES, Pose
from services.dialogue_audio import silent_preview
from services.dialogue_video import DialogueVideoRenderer
from services.figures import FIGURES, MOAI_PICTURE, STONE_MOUTH_Y, FigurePose, draw_character, draw_figure
from services.ffmpeg_utils import media_duration
from services.perched_stage import (HOST_FLOOR, HOST_SCALE, LAYER_TOP, PUSH_IN, REALISATION_SECONDS, PerchedStage,
                                    _Spot)
from services.visual_cards import chat_card, emoji_picture, icons_card
from services.voice_effects import deepened
from services.word_aligner import WordTiming

LINES = [DialogueLine("gull", "shocked", "It said yes!"), DialogueLine("stone", "deadpan", "")]


class FigureTests(unittest.TestCase):

    def test_every_figure_is_a_character_and_draws_every_pose(self):
        for key in FIGURES:
            self.assertTrue(character(key).figure)
            for emotion in EXPRESSIONS:
                self.assertEqual(draw_character(key, Pose(emotion)).size, (CANVAS_W, CANVAS_H))
            for gesture in GESTURES:
                draw_character(key, Pose(gesture=gesture))

    def test_every_mouth_shape_is_distinct_enough_to_lip_sync(self):
        for key in FIGURES:
            mouths = {draw_character(key, Pose(mouth=shape)).tobytes() for shape in MOUTH_SHAPES}
            self.assertEqual(len(mouths), len(MOUTH_SHAPES), key)

    def test_people_are_still_drawn_by_the_rig(self):
        self.assertEqual(draw_character("otto", Pose()).size, (CANVAS_W, CANVAS_H))


    def test_the_stone_head_is_the_emoji_untouched_until_it_speaks(self):
        emoji = Image.open(MOAI_PICTURE).convert("RGBA")
        drawn = draw_figure("stone", FigurePose())
        margin = (emoji.width - drawn.width) // 2
        self.assertEqual(drawn.tobytes(), emoji.crop((margin, 0, margin + drawn.width, drawn.height)).tobytes())
        speaking = np.asarray(draw_figure("stone", FigurePose(mouth="wide")))
        self.assertTrue(np.array_equal(speaking[:900], np.asarray(drawn)[:900]))              # only the mouth moves
        self.assertTrue(np.array_equal(speaking[..., 3], np.asarray(drawn)[..., 3]))          # same outline


class SilentBeatTests(unittest.TestCase):

    def test_a_line_without_words_is_a_close_up_with_a_boom(self):
        scene = plan_lines(LINES)[1]
        self.assertEqual((scene.framing, scene.sound, scene.estimated_seconds), (CLOSE_UP, "boom", SILENT_BEAT_SECONDS))

    def test_it_takes_time_but_has_no_words_to_caption(self):
        with tempfile.TemporaryDirectory() as tmp:
            stare = silent_preview(LINES, os.path.join(tmp, "a.wav")).lines[1]
        self.assertEqual(stare.words, [])
        self.assertAlmostEqual(stare.end - stare.start, SILENT_BEAT_SECONDS)


class PerchedStageTests(unittest.TestCase):

    def setUp(self):
        self.lines = [DialogueLine("gull", "shocked", "It said yes!"), DialogueLine("stone", "deadpan", "It agrees."),
                      DialogueLine("gull", "excited", "I'm a genius?!"), DialogueLine("stone", "deadpan", "")]
        self.folder = tempfile.mkdtemp()
        self.audio = silent_preview(self.lines, os.path.join(self.folder, "a.wav"))
        self.stage = PerchedStage(["gull", "stone"])
        self.timeline = self.stage._timeline(self.audio.lines, plan_lines(self.lines), self.audio.duration)

    def test_the_gull_and_stone_get_their_own_stage(self):
        renderer = DialogueVideoRenderer.__new__(DialogueVideoRenderer)
        renderer.presence, renderer.theme = "animated", "minecraft"
        stage = renderer._stage(["gull", "stone"])
        self.assertIsInstance(stage, PerchedStage)
        self.assertEqual((stage.host, stage.perched), ("stone", "gull"))

    def test_the_gull_flies_down_to_shout_and_stays_for_the_stare(self):
        opening, reply, shout, stare = self.timeline
        self.assertEqual(self.stage._descent(opening.start + 1, opening, None), 0.0)
        self.assertEqual(self.stage._descent(reply.start + 1, reply, opening), 0.0)
        self.assertGreater(self.stage._descent(shout.start + 0.1, shout, reply), 0.0)
        self.assertEqual(self.stage._descent(shout.start + 1, shout, reply), 1.0)
        self.assertEqual(self.stage._descent(stare.start + 1, stare, shout), 1.0)

    def test_on_the_stare_the_camera_pushes_in(self):
        stare = self.timeline[3]
        self.assertEqual(self.stage._host_scale(0.5, self.timeline[0]), HOST_SCALE)
        self.assertAlmostEqual(self.stage._host_scale(stare.start + 5, stare), HOST_SCALE + PUSH_IN)

    def test_the_gull_s_hope_fades_during_the_stare(self):
        stare = self.timeline[3]
        in_face = _Spot(0, 0, 1, descent=1.0, flying=False)
        moods = [self.stage._perched_pose(Pose(), stare.start + t, stare, in_face).emotion
                 for t in (0.1, REALISATION_SECONDS + 0.1)]
        self.assertEqual(moods, ["excited", "nervous"])

    def test_the_face_stays_clear_of_instagram_s_caption(self):
        mouth_y = LAYER_TOP + HOST_FLOOR - (CANVAS_H - STONE_MOUTH_Y) * HOST_SCALE
        self.assertLess(mouth_y, 1560)

    def test_the_layer_covers_the_reel(self):
        layer = self.stage.render(self.audio.lines, self.audio.duration, None, 24000, os.path.join(self.folder, "s.mov"))
        self.assertAlmostEqual(media_duration(layer), self.audio.duration, delta=0.1)


class StareTests(unittest.TestCase):

    def test_cards_leave_when_the_stare_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(LINES, os.path.join(tmp, "a.wav"))
        cues = DialogueReelPipeline.time_cards([Card(0, ("a",), True)], audio.lines, audio.duration)
        self.assertAlmostEqual(cues[0].end, audio.lines[1].start)

    def test_the_music_stops_for_a_stare(self):
        with tempfile.TemporaryDirectory() as tmp:
            lines = silent_preview(LINES, os.path.join(tmp, "a.wav")).lines
        self.assertIn("volume=0", DialogueVideoRenderer._silence_under_stares(lines, plan_lines(LINES)))
        self.assertEqual(DialogueVideoRenderer._silence_under_stares(lines[:1], plan_lines(LINES[:1])), "anull")


class CastFormatTests(unittest.TestCase):

    def test_the_stone_head_s_reels_end_on_a_stare_in_the_tall_layout(self):
        self.assertEqual(closing_stare(["gull", "stone"]).speaker, "stone")
        self.assertEqual(layout_for(["gull", "stone"]), "tall")
        self.assertIsNone(closing_stare(["michael", "dwight"]))

    def test_a_slow_talker_gets_fewer_words(self):
        pipeline = DialogueReelPipeline()
        slow, usual = (pipeline.requirements_for(45, cast).max_words for cast in (["gull", "stone"], ["rex", "otto"]))
        self.assertLess(slow, usual)


class DeepVoiceTests(unittest.TestCase):

    def test_an_octave_down_is_twice_as_long_and_the_words_still_line_up(self):
        audio, words = deepened(np.zeros(2400, np.float32), 24000, [WordTiming("no", 0.02, 0.05)], 12)
        self.assertAlmostEqual(len(audio), 4800, delta=5)
        self.assertAlmostEqual(words[0].end, 0.10)


class IconCardTests(unittest.TestCase):

    def test_the_writer_can_only_use_icons_we_have(self):
        visual = parse_visual_tag('<VISUAL type="icons">\n\U0001f512: Locked\n\U0001f9ff: No such picture\n</VISUAL>')
        self.assertEqual(visual.content, "\U0001f512: Locked")

    def test_icons_appear_one_by_one_without_moving(self):
        rows = ["\U0001f4cd: Where you go", "\U0001f50d: What you search"]
        with tempfile.TemporaryDirectory() as tmp:
            one, both = (Image.open(icons_card(rows, tmp, shown)).copy() for shown in (1, None))
        self.assertEqual(one.size, both.size)
        self.assertNotEqual(one.tobytes(), both.tobytes())

    def test_an_unknown_icon_is_not_fatal(self):
        self.assertIsNone(emoji_picture("?"))


class ChatCardTests(unittest.TestCase):

    def test_a_chat_survives_the_script_format_and_draws(self):
        chat = parse_visual_tag('<VISUAL type="chat">\nYou: Am I smart?\nAI: Yes!\n</VISUAL>')
        self.assertEqual((chat.kind, chat.content), ("chat", "You: Am I smart?\nAI: Yes!"))
        self.assertIn('type="chat"', visual_markup(chat))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(os.path.isfile(chat_card(chat.content.splitlines(), tmp)))


if __name__ == "__main__":
    unittest.main()
