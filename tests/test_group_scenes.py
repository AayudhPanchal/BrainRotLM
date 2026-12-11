"""Group scenes, speaker plates, relationships and interrupted-job recovery."""

import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
from PIL import Image

from config.characters import CHARACTERS, MAX_CAST, character
from config.relationships import RELATIONSHIPS, relationship_notes
from core.comedy_review import MAX_ASKER_WORDS, _numbered_with_limits, word_limit
from core.dialogue_pipeline import MAX_STEP_SECONDS, Card, DialogueReelPipeline, unused_path
from core.dialogue_writer import DialogueWriter
from core.reel_job import ReelJob
from core.scene_plan import plan_lines, reaction_of
from core.script_model import EMOTIONS, DialogueLine, DialogueScript
from core.script_parser import parse_visual_tag
from core.script_review import MIN_LINES_IN_A_GROUP, ScriptRequirements, _quiet_cast
from services.dialogue_audio import silent_preview
from services.dialogue_video import DialogueVideoRenderer, _liveliness
from services.ffmpeg_utils import media_duration
from services.memory_guard import has_room_for
from services.subtitles import _chunk
from services.visual_cards import SHADOW_PAD, flow_card, layers_card
from services.word_aligner import WordTiming
from services.speaker_icons import speaker_icon
from services.voice_design import DesignTake, pitch_error
from services.speaker_plates import REACTIONS, SpeakerPlates, _draw_plate, _Plate

OFFICE = ["michael", "dwight", "jim", "pam", "oscar", "creed"]


def _script(speakers) -> DialogueScript:
    lines = [DialogueLine(speaker, "neutral", f"Line number {i} about caches.") for i, speaker in enumerate(speakers)]
    return DialogueScript("Caches", list(dict.fromkeys(speakers)), "Caches", lines)


class CastTests(unittest.TestCase):

    def test_the_office_cast_is_complete_and_distinct(self):
        for key in OFFICE:
            self.assertIn(key, CHARACTERS)
            self.assertIsNone(character(key).voice.reference_wav)      # designed voices only
        self.assertEqual(len({character(key).color for key in OFFICE}), len(OFFICE))
        self.assertEqual(len({character(key).voice.design for key in OFFICE}), len(OFFICE))

    def test_relationships_only_name_known_characters(self):
        for pair in RELATIONSHIPS:
            self.assertEqual(len(pair), 2)
            self.assertTrue(pair <= set(CHARACTERS))

    def test_the_writer_is_told_how_the_cast_get_on(self):
        prompt = DialogueWriter._system_prompt(["michael", "dwight", "jim"], ScriptRequirements())
        for note in relationship_notes(["michael", "dwight", "jim"]):
            self.assertIn(note, prompt)
        self.assertIn("group scene", prompt)
        self.assertNotIn("group scene", DialogueWriter._system_prompt(["michael", "dwight"], ScriptRequirements()))

    def test_a_silent_group_member_is_flagged(self):
        issues = _quiet_cast(_script(["michael", "dwight", "jim", "michael", "dwight"]))
        self.assertEqual(len(issues), 1)
        self.assertIn("Jim", issues[0])
        self.assertIn(str(MIN_LINES_IN_A_GROUP), issues[0])
        self.assertEqual(_quiet_cast(_script(["michael", "dwight", "michael"])), [])


class SpeakerPlateTests(unittest.TestCase):

    def test_every_reaction_has_words_for_the_plate(self):
        for scene in plan_lines([DialogueLine("michael", emotion, "Hello there.") for emotion in EMOTIONS]):
            for listener in OFFICE:
                self.assertIn(reaction_of(listener, scene), REACTIONS)

    def test_listeners_react_in_their_own_way(self):
        scene = plan_lines([DialogueLine("michael", "excited", "I get it!")])[0]
        self.assertEqual(len({reaction_of(listener, scene) for listener in ("dwight", "jim", "pam")}), 3)

    def test_slots_stay_on_screen_and_apart(self):
        for size in range(1, MAX_CAST + 1):
            stage = SpeakerPlates(OFFICE[:size])
            centers = [stage._slot_center(slot) for slot in range(size)]
            self.assertEqual(len(set(centers)), size)
            for x, _ in centers:
                self.assertGreaterEqual(x - stage._plate_width() / 2, 0)
                self.assertLessEqual(x + stage._plate_width() / 2, 1080)

    def test_speaking_and_listening_plates_differ(self):
        speaking = _draw_plate(_Plate("jim", 400, 1.0, (6,) * 15, ""))
        listening = _draw_plate(_Plate("jim", 400, 1.0, (), "sighs"))
        self.assertNotEqual(speaking.tobytes(), listening.tobytes())

    def test_group_layer_covers_the_reel(self):
        script = _script(["michael", "dwight", "jim"])
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(script.lines, os.path.join(tmp, "a.wav"))
            layer = SpeakerPlates(script.cast).render(audio.lines, audio.duration, np.zeros(24000), 24000,
                                                      os.path.join(tmp, "plates.mov"))
            self.assertAlmostEqual(media_duration(layer), audio.duration, delta=0.1)

    def test_characters_without_a_drawing_get_plates(self):
        renderer = DialogueVideoRenderer.__new__(DialogueVideoRenderer)
        renderer.presence = "animated"
        undrawn = replace(character("pam"), look=None)
        with mock.patch.dict(CHARACTERS, pam=undrawn):
            self.assertIsInstance(renderer._stage(["michael", "pam"]), SpeakerPlates)
        self.assertNotIsInstance(renderer._stage(["rex", "otto"]), SpeakerPlates)
        renderer.presence = "plates"
        self.assertIsInstance(renderer._stage(["rex", "otto"]), SpeakerPlates)


class SteppedDiagramTests(unittest.TestCase):

    def setUp(self):
        self.audio = silent_preview(_script(["michael", "dwight"]).lines, os.path.join(tempfile.mkdtemp(), "a.wav"))

    def test_steps_share_the_card_s_time_and_only_the_first_slides_in(self):
        cues = DialogueReelPipeline.time_cards([Card(0, ("a", "b", "c"), True)], self.audio.lines, 9.0)
        self.assertEqual([(c.start, c.end, c.path) for c in cues],
                         [(0.0, MAX_STEP_SECONDS, "a"), (MAX_STEP_SECONDS, 2 * MAX_STEP_SECONDS, "b"),
                          (2 * MAX_STEP_SECONDS, 9.0, "c")])
        self.assertEqual([c.animate for c in cues], [True, False, False])

    def test_a_short_card_shows_everything_at_once(self):
        cues = DialogueReelPipeline.time_cards([Card(0, ("a", "b", "c"), True)], self.audio.lines, 1.5)
        self.assertEqual([c.path for c in cues], ["c"])

    def test_every_step_looks_different_at_the_same_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            for draw, steps in ((flow_card, ["One", "Two"]), (layers_card, ["A: x", "B: y"]), (layers_card, ["A", "B"])):
                cards = [Image.open(draw(steps, "Title", tmp, active)).copy() for active in (0, 1, None)]
                self.assertEqual(len({card.tobytes() for card in cards}), 3)
                self.assertEqual(len({card.size for card in cards}), 1)


class ReadabilityTests(unittest.TestCase):

    def test_long_words_do_not_push_a_caption_onto_a_second_row(self):
        words = [WordTiming(word, i, i + 1) for i, word in enumerate("using probabilities based on it".split())]
        rows = [" ".join(w.word for w in chunk) for chunk in _chunk(words, size=3, max_letters=20)]
        self.assertEqual(rows, ["using probabilities", "based on it"])

    def test_a_single_long_word_still_gets_a_row(self):
        words = [WordTiming("internationalisation", 0, 1)]
        self.assertEqual(len(_chunk(words, size=3, max_letters=10)), 1)

    def test_a_long_card_title_stays_inside_the_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            card = Image.open(flow_card(["One", "Two"], "How it predicts the very next word", tmp)).convert("RGB")
        edge = np.asarray(card)[SHADOW_PAD + 30:SHADOW_PAD + 110, SHADOW_PAD + 4:SHADOW_PAD + 24]
        self.assertLess(int(edge.max()), 90)       # only the dark card: no headline touching the edge


class ScriptPolishTests(unittest.TestCase):

    def test_an_apostrophe_does_not_cut_a_caption_short(self):
        visual = parse_visual_tag("""<VISUAL type="image" caption="It's a guess">a robot librarian</VISUAL>""")
        self.assertEqual(visual.caption, "It's a guess")
        visual = parse_visual_tag("""<VISUAL type='image' caption='A wild guess'>a robot librarian</VISUAL>""")
        self.assertEqual(visual.caption, "A wild guess")

    def test_the_comedy_editor_sees_each_line_s_limit(self):
        shown = _numbered_with_limits(_script(["michael", "dwight"]))
        self.assertIn(f"LINE 1 michael (at most {MAX_ASKER_WORDS} words)", shown)
        self.assertIn(f"LINE 2 dwight (at most {word_limit('Line number 1 about caches.')} words)", shown)


class BackgroundTests(unittest.TestCase):

    def test_colourful_footage_beats_glaring_snow_and_darkness(self):
        snow, night = np.full((8, 8, 3), 245, np.uint8), np.full((8, 8, 3), 8, np.uint8)
        meadow = np.zeros((8, 8, 3), np.uint8)
        meadow[...] = (90, 170, 80)
        scores = []
        for frame in (meadow, snow, night):
            with mock.patch("services.dialogue_video.frame_at", return_value=frame):
                scores.append(_liveliness("any.mp4", 0.0, 10.0))
        self.assertEqual(scores.index(max(scores)), 0)


class VoiceAndIconTests(unittest.TestCase):

    def test_pitch_error_is_zero_inside_the_range_and_grows_outside(self):
        self.assertEqual(pitch_error(120, (105, 150)), 0.0)
        self.assertAlmostEqual(pitch_error(300, (105, 150)), 12.0)     # an octave too high
        self.assertEqual(pitch_error(300, None), 0.0)

    def test_a_voice_at_the_wrong_pitch_loses(self):
        silence = np.zeros(10, dtype=np.float32)
        too_high = DesignTake(silence, 24000, words_heard=1.0, pace=2.7, pitch_error=pitch_error(230, (105, 150)))
        right = DesignTake(silence, 24000, words_heard=0.95, pace=2.9)
        self.assertGreater(right.score, too_high.score)

    def test_everyone_in_the_office_has_their_own_icon(self):
        icons = {speaker_icon(key, (200, 200, 200), 80).tobytes() for key in OFFICE}
        self.assertEqual(len(icons), len(OFFICE))
        self.assertEqual(speaker_icon("rex", (200, 200, 200), 80).size, (80, 80))      # no icon: a letter


class JobRecoveryTests(unittest.TestCase):

    def test_skipping_pictures_for_memory_keeps_the_same_job(self):
        pipeline = DialogueReelPipeline()
        before = pipeline._job("Caches", ["jim"], 45).directory
        pipeline._skip_pictures = True
        self.assertEqual(pipeline._job("Caches", ["jim"], 45).directory, before)
        os.rmdir(before)

    def test_a_new_reel_never_overwrites_an_earlier_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = os.path.join(tmp, "caches.mp4")
            self.assertEqual(unused_path(first), first)
            open(first, "w").close()
            self.assertEqual(unused_path(first), os.path.join(tmp, "caches_2.mp4"))

    def test_a_stage_that_does_not_fit_in_memory_is_skipped(self):
        self.assertTrue(has_room_for("a tiny model", 0.0))
        self.assertFalse(has_room_for("a huge model", 10_000.0))

    def test_progress_survives_and_is_cleared(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = {"topic": "Caches", "cast": ["michael", "dwight"]}
            ReelJob(tmp, "caches", request).save_draft(_script(["michael", "dwight"]))
            again = ReelJob(tmp, "caches", request)
            self.assertEqual(len(again.saved_draft().lines), 2)
            self.assertIsNone(again.saved_script())
            self.assertIsNone(ReelJob(tmp, "caches", {**request, "cast": ["jim"]}).saved_draft())
            again.start_over()
            self.assertIsNone(again.saved_draft())

    def test_a_damaged_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = ReelJob(tmp, "caches", {})
            with open(job.path("draft.json"), "w") as f:
                f.write("{half a fi")
            self.assertIsNone(job.saved_draft())


if __name__ == "__main__":
    unittest.main()
