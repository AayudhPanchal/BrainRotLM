"""Comedy review: punch-up parsing, fail-open, line-level application and its safety checks."""

import unittest

from core.comedy_review import MAX_PUNCH_UPS, ComedyEditor, PunchUp, apply_punch_ups, usable_punch_ups
from core.dialogue_writer import DialogueWriter
from core.script_finishing import fill_visual_gaps
from core.script_model import DialogueLine, DialogueScript, Visual
from core.script_review import ScriptRequirements
from tests.fake_llm import NO_FINDINGS, ScriptedLLM, findings, punch_ups


def _script() -> DialogueScript:
    return DialogueScript("Hash maps", ["michael", "dwight"], "Hash maps",
                          [DialogueLine("michael", "confused", "What is a hash map?"),
                           DialogueLine("dwight", "neutral", "It stores values by key.")],
                          [Visual("keypoint", "Key -> value", 0)])


LOOSE = ScriptRequirements(min_lines=1, max_lines=10, min_words=1, max_words=200, min_visuals=0, max_visuals=10)
PUNCH = punch_ups((2, "generic", "Dwight: False. It stores values by key, like my beet ledger."))


class ParsingTests(unittest.TestCase):

    def test_punch_ups_are_capped(self):
        answer = punch_ups(*[(i, "flat", "something funnier") for i in range(1, 9)])
        usable = usable_punch_ups(answer)
        self.assertEqual(len(usable), MAX_PUNCH_UPS)
        self.assertEqual(usable[0], PunchUp(1, "flat", "something funnier"))

    def test_the_replacement_loses_a_name_label_quotes_and_an_echoed_arrow(self):
        answer = punch_ups((4, "out of character", 'So it guesses? -> Michael: "So it guesses, like me at bingo?"'))
        self.assertEqual(usable_punch_ups(answer)[0].replacement, "So it guesses, like me at bingo?")

    def test_the_review_asks_for_structured_output(self):
        llm = ScriptedLLM(PUNCH)
        self.assertEqual(ComedyEditor(llm).review(_script())[0].line_number, 2)

    def test_none_and_errors_give_no_punch_ups(self):
        self.assertEqual(ComedyEditor(ScriptedLLM(punch_ups())).review(_script()), [])
        self.assertEqual(ComedyEditor(ScriptedLLM(error=RuntimeError("down"))).review(_script()), [])


class ApplyTests(unittest.TestCase):

    def test_only_the_named_line_changes(self):
        original = _script()
        punched = apply_punch_ups(original, usable_punch_ups(PUNCH))
        self.assertIn("beet ledger", punched.lines[1].text)
        self.assertEqual(punched.lines[1].emotion, "neutral")
        self.assertEqual(punched.lines[0], original.lines[0])
        self.assertEqual(original.lines[1].text, "It stores values by key.")     # the input is untouched

    def test_out_of_range_and_ballooning_replacements_are_skipped(self):
        long_one = " ".join(["word"] * 40)
        punched = apply_punch_ups(_script(), [PunchUp(9, "x", "nope"), PunchUp(1, "x", long_one)])
        self.assertEqual([line.text for line in punched.lines], [line.text for line in _script().lines])


class WriterPunchUpTests(unittest.TestCase):

    def test_punch_up_is_applied_when_the_facts_hold(self):
        llm = ScriptedLLM(PUNCH, NO_FINDINGS)
        punched = DialogueWriter(llm, fact_check=True)._punch_up(_script(), LOOSE)
        self.assertIn("beet ledger", punched.lines[1].text)
        self.assertEqual(llm.calls, 2)          # review, then a fact check of the punched script

    def test_punch_up_with_wrong_facts_is_discarded(self):
        llm = ScriptedLLM(PUNCH, findings(("LINE", 2, "wrong", "right")))
        script = _script()
        self.assertIs(DialogueWriter(llm, fact_check=True)._punch_up(script, LOOSE), script)


class VisualGapTests(unittest.TestCase):

    def test_a_long_stretch_under_one_card_gets_a_new_visual(self):
        script = DialogueScript("T", ["michael", "dwight"], "T",
                                [DialogueLine("michael" if i % 2 else "dwight", "neutral", f"Line {i}.")
                                 for i in range(5)],
                                [Visual("keypoint", "Start", 0)])
        llm = ScriptedLLM('<VISUAL type="flow" caption="Steps">Ask\nHash\nFind</VISUAL>')
        filled = fill_visual_gaps(llm, script, system_prompt="sys")
        self.assertEqual([v.kind for v in filled.visuals], ["keypoint", "flow"])
        self.assertEqual(filled.visuals[1].line_index, 2)
        self.assertEqual(filled.visual_gaps(3), [])

    def test_an_unusable_answer_leaves_the_script_as_it_was(self):
        script = DialogueScript("T", ["michael"], "T",
                                [DialogueLine("michael", "neutral", f"Line {i}.") for i in range(5)],
                                [Visual("keypoint", "Start", 0)])
        filled = fill_visual_gaps(ScriptedLLM("I would add a diagram here."), script, "sys")
        self.assertEqual(len(filled.visuals), 1)


if __name__ == "__main__":
    unittest.main()
