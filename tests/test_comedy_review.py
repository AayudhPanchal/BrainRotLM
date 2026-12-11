"""Comedy review: punch-up parsing, fail-open, line-level application and its safety checks."""

import unittest
from types import SimpleNamespace

from core.comedy_review import MAX_PUNCH_UPS, ComedyEditor, PunchUp, apply_punch_ups, parse_punch_ups
from core.dialogue_writer import DialogueWriter
from core.script_model import DialogueLine, DialogueScript, Visual
from core.script_review import ScriptRequirements


class ScriptedLLM:
    """Replies with each answer in turn (the last one repeats)."""

    def __init__(self, *answers, error=None):
        self.answers, self.error, self.calls = list(answers), error, 0

    def invoke(self, messages):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(content=self.answers[min(self.calls, len(self.answers)) - 1])


def _script() -> DialogueScript:
    return DialogueScript("Hash maps", ["michael", "dwight"], "Hash maps",
                          [DialogueLine("michael", "confused", "What is a hash map?"),
                           DialogueLine("dwight", "neutral", "It stores values by key.")],
                          [Visual("keypoint", "Key -> value", 0)])


LOOSE = ScriptRequirements(min_lines=1, max_lines=10, min_words=1, max_words=200, min_visuals=0, max_visuals=10)
PUNCH = "LINE 2: generic -> Dwight: False. It stores values by key, like my beet ledger."


class ParsingTests(unittest.TestCase):

    def test_punch_ups_are_parsed_and_capped(self):
        answer = "\n".join(f"- LINE {i}: flat -> something funnier" for i in range(1, 9)) + "\nchatter"
        punch_ups = parse_punch_ups(answer)
        self.assertEqual(len(punch_ups), MAX_PUNCH_UPS)
        self.assertEqual(punch_ups[0], PunchUp(1, "flat", "something funnier"))

    def test_the_replacement_is_the_last_arrow_without_a_name_label_or_quotes(self):
        answer = 'LINE 4: out of character -> Michael: So it guesses? -> Michael: "So it guesses, like me at bingo?"'
        self.assertEqual(parse_punch_ups(answer)[0].replacement, "So it guesses, like me at bingo?")

    def test_none_and_errors_give_no_punch_ups(self):
        self.assertEqual(ComedyEditor(ScriptedLLM("NONE")).review(_script()), [])
        self.assertEqual(ComedyEditor(ScriptedLLM(error=RuntimeError("down"))).review(_script()), [])


class ApplyTests(unittest.TestCase):

    def test_only_the_named_line_changes(self):
        original = _script()
        punched = apply_punch_ups(original, parse_punch_ups(PUNCH))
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
        llm = ScriptedLLM(PUNCH, "NONE")
        punched = DialogueWriter(llm, fact_check=True)._punch_up(_script(), LOOSE)
        self.assertIn("beet ledger", punched.lines[1].text)
        self.assertEqual(llm.calls, 2)          # review, then a fact check of the punched script

    def test_punch_up_with_wrong_facts_is_discarded(self):
        llm = ScriptedLLM(PUNCH, "LINE 2: wrong -> right")
        script = _script()
        self.assertIs(DialogueWriter(llm, fact_check=True)._punch_up(script, LOOSE), script)


class VisualGapTests(unittest.TestCase):

    def test_a_long_stretch_under_one_card_gets_a_new_visual(self):
        script = DialogueScript("T", ["michael", "dwight"], "T",
                                [DialogueLine("michael" if i % 2 else "dwight", "neutral", f"Line {i}.")
                                 for i in range(5)],
                                [Visual("keypoint", "Start", 0)])
        llm = ScriptedLLM('<VISUAL type="flow" caption="Steps">Ask\nHash\nFind</VISUAL>')
        filled = DialogueWriter(llm)._fill_visual_gaps(script, system_prompt="sys")
        self.assertEqual([v.kind for v in filled.visuals], ["keypoint", "flow"])
        self.assertEqual(filled.visuals[1].line_index, 2)
        self.assertEqual(filled.visual_gaps(3), [])

    def test_an_unusable_answer_leaves_the_script_as_it_was(self):
        script = DialogueScript("T", ["michael"], "T",
                                [DialogueLine("michael", "neutral", f"Line {i}.") for i in range(5)],
                                [Visual("keypoint", "Start", 0)])
        filled = DialogueWriter(ScriptedLLM("I would add a diagram here."))._fill_visual_gaps(script, "sys")
        self.assertEqual(len(filled.visuals), 1)


if __name__ == "__main__":
    unittest.main()
