"""The writer plans what to teach, and thin explanations are sent back."""

import unittest

from core.dialogue_writer import DialogueWriter
from core.script_model import DialogueLine, DialogueScript, Visual
from core.script_review import ScriptRequirements, _role_issues, _visual_issues
from tests.test_comedy_review import ScriptedLLM

THIN = "It is remote servers."
RICH = "Your photo is copied onto three machines, so one can break and you keep it."


def _script(explanation: str) -> DialogueScript:
    return DialogueScript("The cloud", ["gull", "stone"], "The cloud", [
        DialogueLine("gull", "confused", "Is it raining files?"), DialogueLine("stone", "deadpan", explanation),
        DialogueLine("gull", "shocked", "So where are they?"), DialogueLine("stone", "deadpan", explanation)])


class LessonPlanTests(unittest.TestCase):

    def test_the_plan_is_handed_to_the_writer(self):
        writer = DialogueWriter(ScriptedLLM("MISUNDERSTANDING: rain\nFACT 1: rented computers"), fact_check=False, punch_up=False)
        self.assertIn("rented computers", writer._brief("The cloud", ["gull", "stone"]))

    def test_without_a_usable_plan_the_topic_is_enough(self):
        writer = DialogueWriter(ScriptedLLM("I like turtles"), fact_check=False, punch_up=False)
        self.assertEqual(writer._brief("The cloud", ["gull", "stone"]), "Topic: The cloud")

    def test_thin_explanations_are_flagged_and_rich_ones_are_not(self):
        self.assertTrue(any("too thin" in issue for issue in _role_issues(_script(THIN))))
        self.assertFalse(any("too thin" in issue for issue in _role_issues(_script(RICH))))

    def test_a_diagram_too_tall_for_the_layout_is_flagged(self):
        script = _script(RICH)
        script.visuals = [Visual("flow", "a\nb\nc\nd", 0)]
        self.assertTrue(any("4 steps" in issue for issue in _visual_issues(script, ScriptRequirements(max_diagram_steps=3))))
        self.assertFalse(any("4 steps" in issue for issue in _visual_issues(script, ScriptRequirements())))


if __name__ == "__main__":
    unittest.main()
