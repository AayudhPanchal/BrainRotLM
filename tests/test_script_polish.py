"""Late script polish: code only where it belongs, read-aloud check, keypoint rows, flow cards."""

import tempfile
import unittest
from dataclasses import replace

from PIL import Image

from core.dialogue_writer import DialogueWriter
from core.script_finishing import without_unwanted_code
from core.script_model import DialogueLine, DialogueScript, Visual
from core.script_parser import parse_visual_tag
from core.script_review import ScriptRequirements, find_issues
from core.scene_plan import plan_lines
from services.character_animator import CharacterStage, Motion, _Line
from services.visual_cards import flow_card, layers_card

LOOSE = ScriptRequirements(min_lines=1, max_lines=9, min_words=1, max_words=200, min_visuals=0, max_visuals=9)
NO_CODE = ScriptRequirements(min_lines=1, max_lines=9, min_words=1, max_words=200, min_visuals=0, max_visuals=9,
                             allow_code=False)


class Reply:
    def __init__(self, content):
        self.content = content


class ScriptedLLM:
    """Answers with the given replies in order; raises when it runs out."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, messages):
        return Reply(self.replies.pop(0))


class RecordingLLM(ScriptedLLM):
    """Also remembers the messages of every call."""

    def __init__(self, *replies):
        super().__init__(*replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(messages)
        return super().invoke(messages)


def _script(visuals=()):
    return DialogueScript("Magnets", ["rex", "otto"], "Magnets",
                          [DialogueLine("rex", "excited", "So magnets are just sticky air?"),
                           DialogueLine("otto", "deadpan", "No. That's what said. Air.")],
                          list(visuals))


class CodeOnScreenTests(unittest.TestCase):

    def test_the_model_decides_whether_a_topic_shows_code(self):
        self.assertFalse(DialogueWriter(ScriptedLLM("NO"))._topic_shows_code("How magnets work"))
        self.assertTrue(DialogueWriter(ScriptedLLM("YES"))._topic_shows_code("Binary search"))

    def test_code_stays_allowed_when_the_model_is_unavailable(self):
        self.assertTrue(DialogueWriter(ScriptedLLM())._topic_shows_code("Binary search"))

    def test_code_is_flagged_and_dropped_on_topics_without_any(self):
        script = _script([Visual("code", "model = Magnet()", 0), Visual("highlight", "1", 1)])
        self.assertTrue(any("no code worth showing" in issue for issue in find_issues(script, NO_CODE)))
        self.assertEqual(without_unwanted_code(script, NO_CODE).visuals, [])


class ReadAloudTests(unittest.TestCase):

    def test_a_garbled_line_is_rewritten(self):
        llm = ScriptedLLM("LINE 2: not a sentence", "No. Magnets line up tiny electron spins.")
        fixed = DialogueWriter(llm, fact_check=False)._fix_garbled_lines(_script(), LOOSE, "brief")
        self.assertEqual(fixed.lines[1].text, "No. Magnets line up tiny electron spins.")
        self.assertEqual(fixed.lines[0].text, _script().lines[0].text)

    def test_quoting_a_line_back_is_not_a_problem(self):
        script = _script()
        llm = ScriptedLLM("LINE 1: So magnets are just sticky air?")
        self.assertIs(DialogueWriter(llm, fact_check=False)._fix_garbled_lines(script, LOOSE, "brief"), script)

    def test_a_natural_script_is_left_alone(self):
        script = _script()
        self.assertIs(DialogueWriter(ScriptedLLM("NONE"))._fix_garbled_lines(script, LOOSE, "brief"), script)


class FillerTests(unittest.TestCase):

    def test_several_bare_catchphrases_are_filler_but_one_is_a_punchline(self):
        script = _script()
        script.lines[0].text = "Grandma, we're rich!"
        self.assertFalse(any("catchphrase" in issue for issue in find_issues(script, LOOSE)))
        script.lines[1].text = "Packet, don't look."
        self.assertTrue(any("only a catchphrase" in issue for issue in find_issues(script, LOOSE)))

    def test_a_vague_explanation_is_flagged_but_the_askers_guess_is_not(self):
        script = _script()
        script.lines[0].text = "So it's a super smart fridge?"
        self.assertFalse(any("explains nothing" in issue for issue in find_issues(script, LOOSE)))
        script.lines[1].text = "It's a complex system that learns patterns."
        self.assertTrue(any("explains nothing" in issue for issue in find_issues(script, LOOSE)))

    def test_a_painted_picture_with_writing_is_flagged(self):
        script = _script([Visual("image", "a spotlight on a sentence", 0, caption="Focus on context")])
        self.assertFalse(any("contains writing" in issue for issue in find_issues(script, LOOSE)))
        painted = replace(LOOSE, generated_images=True)
        self.assertTrue(any("contains writing" in issue for issue in find_issues(script, painted)))


class KeypointRowTests(unittest.TestCase):

    def _content(self, text):
        return parse_visual_tag(f'<VISUAL type="keypoint">{text}</VISUAL>').content

    def test_a_long_row_splits_into_headline_and_bullets(self):
        self.assertEqual(self._content("Predicts the next token · Uses attention to find context").splitlines(),
                         ["Predicts the next token", "Uses attention to find context"])

    def test_a_short_headline_with_a_dot_stays_whole(self):
        self.assertEqual(self._content("O(n) time · O(1) space"), "O(n) time · O(1) space")


class FlowCardTests(unittest.TestCase):

    def test_long_steps_draw_more_text_than_their_first_line(self):
        long_step = "Attention weights are calculated between every pair of tokens"
        first_line = "Attention weights are"
        with tempfile.TemporaryDirectory() as tmp:
            full = Image.open(flow_card([long_step, "Done"], "", tmp))
            cut = Image.open(flow_card([first_line, "Done"], "", tmp))
            self.assertEqual(full.size, cut.size)
            self.assertNotEqual(full.tobytes(), cut.tobytes())


class RevisionMemoryTests(unittest.TestCase):

    def test_each_revision_sees_only_the_latest_draft(self):
        draft = '<DIALOGUE><LINE speaker="rex" emotion="excited">Draft {}.</LINE></DIALOGUE>'
        llm = RecordingLLM("no plan", *[draft.format(n) for n in range(4)])
        strict = replace(LOOSE, min_words=50, allow_code=False)
        DialogueWriter(llm, fact_check=False, punch_up=False).generate("Magnets", ["rex", "otto"], strict)
        self.assertEqual([len(messages) for messages in llm.seen[1:5]], [2, 4, 4, 4])
        self.assertIn("Draft 2", llm.seen[4][2].content)


class LayersCardTests(unittest.TestCase):

    def test_four_big_rows_still_fit_the_card_area(self):
        from config import reel_style
        levels = [f"Level {i}: what it does" for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            with Image.open(layers_card(levels, "Stack", tmp)) as card:
                self.assertLessEqual(card.height, reel_style.CARD_MAX_H)


class GestureTests(unittest.TestCase):

    def test_arms_change_during_a_line(self):
        scene = plan_lines(_script().lines)[0]
        line, stage = _Line(scene, 0.0, 5.0, []), CharacterStage(["rex", "otto"])
        first = stage._speaking_gesture(0.1, line)
        self.assertEqual(first, scene.gesture)
        self.assertNotEqual(first, stage._speaking_gesture(Motion().gesture_seconds + 0.1, line))


if __name__ == "__main__":
    unittest.main()
