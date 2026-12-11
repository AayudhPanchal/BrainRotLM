"""Scene planning: every line becomes a directed beat the animator and renderer follow."""

import json
import os
import tempfile
import unittest

from core.scene_plan import PUNCH_IN, TWO_SHOT, normalize_word, plan_lines, plan_scenes, save_plan
from core.script_model import DialogueLine, DialogueScript, Visual


def _script() -> DialogueScript:
    return DialogueScript(
        topic="Hash maps", cast=["michael", "dwight"], title="Hash maps",
        lines=[DialogueLine("michael", "shocked", "Wait, it finds anything in one step?"),
               DialogueLine("dwight", "neutral", "Yes. The hash tells it exactly which bucket to check."),
               DialogueLine("dwight", "neutral", "No searching. Just math."),
               DialogueLine("michael", "annoyed", "I hate math.")],
        visuals=[Visual("keypoint", "O(1) lookups", 0), Visual("flow", "Key\nHash\nBucket", 1)],
    )


class ScenePlanTests(unittest.TestCase):

    def test_one_scene_per_line_with_its_visual(self):
        scenes = plan_scenes(_script())
        self.assertEqual([s.index for s in scenes], [0, 1, 2, 3])
        self.assertEqual([s.visual for s in scenes], ["keypoint", "flow", None, None])

    def test_shock_punches_in_with_a_boom(self):
        shocked, explaining = plan_scenes(_script())[:2]
        self.assertEqual((shocked.framing, shocked.sound), (PUNCH_IN, "boom"))
        self.assertEqual((explaining.framing, explaining.sound), (TWO_SHOT, None))

    def test_explaining_lines_alternate_palm_and_point(self):
        scenes = plan_scenes(_script())
        self.assertEqual({scenes[1].gesture, scenes[2].gesture}, {"explain", "point"})

    def test_listeners_react_to_the_speaker(self):
        annoyed = plan_scenes(_script())[3]
        self.assertEqual(annoyed.listener_reaction, "nervous")
        self.assertEqual(annoyed.gesture, "cross")

    def test_key_terms_from_the_screen_are_emphasised(self):
        scenes = plan_scenes(_script())
        self.assertIn("bucket", scenes[1].emphasis)       # on the flow card
        self.assertIn("hash", scenes[1].emphasis)         # in the flow card, said aloud
        self.assertNotIn("exactly", scenes[1].emphasis)   # not on screen
        self.assertEqual(normalize_word("Tokens,"), "token")

    def test_emphasis_is_capped_so_something_still_stands_out(self):
        script = _script()
        script.visuals.append(Visual("keypoint", "alpha bravo charlie delta foxtrot", 3))
        script.lines[3].text = "alpha bravo charlie delta foxtrot"
        self.assertEqual(len(plan_scenes(script)[3].emphasis), 3)

    def test_captions_colour_the_key_terms(self):
        from services.dialogue_audio import silent_preview
        from services.subtitles import write_captions
        scenes = plan_scenes(_script())
        with tempfile.TemporaryDirectory() as tmp:
            audio = silent_preview(_script().lines, os.path.join(tmp, "a.wav"))
            for style in ("karaoke", "bold_pop", "tiktok_blast", "neon"):
                path = os.path.join(tmp, f"{style}.ass")
                write_captions(audio.lines, path, captions=style, center_y=960, scenes=scenes)
                with open(path, encoding="utf-8") as f:
                    self.assertIn("&H00AEF069", f.read(), style)      # keyword colour (69F0AE)

    def test_bare_lines_can_be_planned(self):
        scenes = plan_lines(_script().lines)
        self.assertTrue(all(scene.visual is None for scene in scenes))
        self.assertGreater(scenes[1].estimated_seconds, scenes[3].estimated_seconds)

    def test_plan_is_saved_as_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scenes.json")
            save_plan(plan_scenes(_script()), path)
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
        self.assertEqual(saved[0]["speaker"], "michael")
        self.assertEqual(saved[0]["framing"], PUNCH_IN)


if __name__ == "__main__":
    unittest.main()
