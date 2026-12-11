"""The cast registry, the cartoon rig and the animated character stage."""

import os
import tempfile
import unittest

import numpy as np

from config.characters import CHARACTERS, DEFAULT_CAST, character, speaker_color
from core.script_model import DialogueLine
from services.character_animator import CharacterStage, _blink_times, _is_blinking, Motion
from services.character_rig import CANVAS_H, CANVAS_W, EXPRESSIONS, GESTURES, MOUTH_SHAPES, Pose, render_pose
from services.dialogue_audio import silent_preview
from services.ffmpeg_utils import media_duration


class CastTests(unittest.TestCase):

    def test_default_cast_is_registered(self):
        for key in DEFAULT_CAST:
            self.assertIn(key, CHARACTERS)
            self.assertTrue(character(key).persona)
            self.assertTrue(character(key).voice.design)

    def test_unknown_character_is_a_clear_error(self):
        with self.assertRaises(KeyError):
            character("nobody")

    def test_designed_voice_lives_in_the_voice_folder(self):
        self.assertTrue(character("rex").voice_path.endswith("voices/designed/rex.wav"))
        self.assertEqual(character("rex").voice_transcript, character("rex").voice.sample_text)

    def test_unknown_speaker_gets_the_default_colour(self):
        self.assertEqual(speaker_color("rex"), CHARACTERS["rex"].color)
        self.assertEqual(len(speaker_color("nobody")), 6)


class RigTests(unittest.TestCase):

    def test_every_pose_draws_at_canvas_size(self):
        for emotion in EXPRESSIONS:
            for gesture in GESTURES:
                image = render_pose("otto", Pose(emotion, "closed", False, gesture))
                self.assertEqual(image.size, (CANVAS_W, CANVAS_H))

    def test_mouth_shapes_and_blinks_change_the_face(self):
        faces = {render_pose("rex", Pose(mouth=shape)).tobytes() for shape in MOUTH_SHAPES}
        self.assertEqual(len(faces), len(MOUTH_SHAPES))
        self.assertNotEqual(render_pose("rex", Pose()).tobytes(), render_pose("rex", Pose(blinking=True)).tobytes())

    def test_emotions_look_different(self):
        faces = {render_pose("rex", Pose(emotion)).tobytes() for emotion in EXPRESSIONS}
        self.assertEqual(len(faces), len(EXPRESSIONS))

    def test_head_motion_moves_only_the_head(self):
        still = np.asarray(render_pose("dwight", Pose()))
        tilted = np.asarray(render_pose("dwight", Pose(head_tilt=8, head_drop=6)))
        chest_rows = slice(560, CANVAS_H)
        self.assertTrue(np.array_equal(still[chest_rows], tilted[chest_rows]))
        self.assertFalse(np.array_equal(still, tilted))

    def test_gaze_and_brow_emphasis_change_the_face(self):
        base = render_pose("michael", Pose()).tobytes()
        self.assertNotEqual(base, render_pose("michael", Pose(gaze=0.0)).tobytes())
        self.assertNotEqual(base, render_pose("michael", Pose(brow_raise=9)).tobytes())

    def test_a_character_without_a_jacket_draws_in_shirt_sleeves(self):
        self.assertIsNone(character("dwight").look.jacket)
        self.assertEqual(character("dwight").look.sleeve, character("dwight").look.shirt)
        self.assertEqual(render_pose("dwight", Pose(gesture="raise")).size, (CANVAS_W, CANVAS_H))

    def test_mirroring_flips_the_drawing(self):
        pose = Pose(gesture="point")
        plain = np.asarray(render_pose("rex", pose))
        mirrored = np.asarray(render_pose("rex", pose, mirrored=True))
        self.assertTrue(np.array_equal(plain[:, ::-1], mirrored))


class StageTests(unittest.TestCase):

    def test_blinks_are_short_and_repeatable(self):
        motion = Motion()
        times = _blink_times("rex", 30.0, motion)
        self.assertEqual(times, _blink_times("rex", 30.0, motion))
        self.assertTrue(_is_blinking(times, times[0] + 0.05, motion.blink_seconds))
        self.assertFalse(_is_blinking(times, times[0] + 0.5, motion.blink_seconds))

    def test_layer_video_covers_the_reel(self):
        lines = [DialogueLine("rex", "excited", "Wait, what is a hash map?"),
                 DialogueLine("otto", "annoyed", "It maps keys to values. Obviously.")]
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(lines, os.path.join(tmp, "a.wav"))
            layer = CharacterStage(["rex", "otto"]).render(audio.lines, audio.duration, None, 24000,
                                                           os.path.join(tmp, "stage.mov"))
            self.assertAlmostEqual(media_duration(layer), audio.duration, delta=0.1)


class VoiceDesignTests(unittest.TestCase):

    def test_the_clearest_natural_take_wins(self):
        from services.voice_design import DesignTake
        silence = np.zeros(10, dtype=np.float32)
        mumbled = DesignTake(silence, 24000, words_heard=0.7, pace=2.7)
        rushed = DesignTake(silence, 24000, words_heard=1.0, pace=4.5)
        clear = DesignTake(silence, 24000, words_heard=0.98, pace=2.8)
        self.assertIs(max([mumbled, rushed, clear], key=lambda take: take.score), clear)


class SoundEffectTests(unittest.TestCase):

    def test_boom_is_deep_and_cached(self):
        import soundfile as sf
        from services.sound_fx import boom
        with tempfile.TemporaryDirectory() as tmp:
            path = boom(tmp)
            self.assertEqual(path, boom(tmp))
            audio, sr = sf.read(path)
            spectrum = np.abs(np.fft.rfft(audio[:, 0]))
            peak_hz = np.argmax(spectrum) * sr / len(audio)
            self.assertLess(peak_hz, 150)

    def test_composed_music_loops_at_its_tempo(self):
        from services.music import MusicRecipe, compose
        recipe = MusicRecipe(bars=4)
        track = compose(recipe)
        self.assertEqual(track.shape, (int(recipe.seconds * 44100), 2))
        self.assertLessEqual(np.abs(track).max(), 0.71)
        self.assertLess(np.abs(track[[0, -1]]).max(), 0.01)     # silent edges: no click when looped

    def test_pop_is_short_stereo_and_cached(self):
        import soundfile as sf
        from services.sound_fx import pop
        with tempfile.TemporaryDirectory() as tmp:
            path = pop(tmp)
            self.assertEqual(path, pop(tmp))
            audio, sr = sf.read(path)
            self.assertEqual(audio.shape[1], 2)
            self.assertLess(len(audio) / sr, 0.2)
            self.assertLess(np.abs(audio[-50:]).max(), 0.05)     # fades out: no click at the end


if __name__ == "__main__":
    unittest.main()
