"""Targeted fixes: only flagged lines/visuals change; unusable answers change nothing."""

import unittest
from types import SimpleNamespace

from core.dialogue_writer import DialogueWriter
from core.script_model import DialogueLine, DialogueScript, Visual
from core.script_review import ScriptRequirements
from core.targeted_fixes import TargetedFixer, parse_flags


class ScriptedLLM:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=self.answers[min(self.calls, len(self.answers)) - 1])


def _script() -> DialogueScript:
    return DialogueScript("ChatGPT", ["michael", "dwight"], "ChatGPT",
                          [DialogueLine("michael", "shocked", "So it's a giant lookup table of sentences?"),
                           DialogueLine("dwight", "deadpan", "Exactly. A lookup table."),
                           DialogueLine("michael", "proud", "I knew it.")],
                          [Visual("keypoint", "It looks things up", 0),
                           Visual("flow", "Text in\nPredict\nRepeat", 1, caption="Generation")])


LOOSE = ScriptRequirements(min_lines=1, max_lines=10, min_words=1, max_words=200, min_visuals=0, max_visuals=10)


class FlagTests(unittest.TestCase):

    def test_findings_become_flags(self):
        flags = parse_flags(["Fact check — LINE 2: affirms lookup table -> it predicts tokens",
                             "Fact check — VISUAL 1: wrong headline -> predicts the next token",
                             "Some unrelated issue"])
        self.assertEqual([(f.kind, f.number) for f in flags], [("LINE", 2), ("VISUAL", 1)])


class FixerTests(unittest.TestCase):

    def test_only_the_flagged_line_changes(self):
        llm = ScriptedLLM("False. It predicts the next token, one at a time.")
        script = _script()
        fixed = TargetedFixer(llm, "sys").fix(script, ["Fact check — LINE 2: wrong -> right"])
        self.assertEqual(fixed.lines[1].text, "False. It predicts the next token, one at a time.")
        self.assertEqual(fixed.lines[1].speaker, "dwight")
        self.assertEqual(fixed.lines[0].text, script.lines[0].text)
        self.assertEqual(script.lines[1].text, "Exactly. A lookup table.")     # input untouched

    def test_a_flagged_visual_is_replaced_by_one_of_the_same_kind(self):
        llm = ScriptedLLM('<VISUAL type="keypoint">It predicts the next token</VISUAL>')
        fixed = TargetedFixer(llm, "sys").fix(_script(), ["Fact check — VISUAL 1: wrong -> right"])
        self.assertEqual(fixed.visuals[0].content, "It predicts the next token")
        self.assertEqual(fixed.visuals[0].line_index, 0)

    def test_unusable_answers_change_nothing(self):
        fixer = TargetedFixer(ScriptedLLM('<VISUAL type="image">a robot</VISUAL>'), "sys")
        script = _script()
        fixed = fixer.fix(script, ["Fact check — VISUAL 1: x -> y", "Fact check — LINE 9: x -> y"])
        self.assertEqual(fixed.visuals, script.visuals)
        self.assertEqual(fixed.lines, script.lines)


class WriterFactFixTests(unittest.TestCase):

    def test_fixes_are_kept_when_fewer_problems_remain(self):
        llm = ScriptedLLM("False. It predicts the next token.", "NONE")
        writer = DialogueWriter(llm, punch_up=False)
        fixed = writer._fix_facts(_script(), ["Fact check — LINE 2: wrong -> right"], LOOSE, "sys")
        self.assertEqual(fixed.lines[1].text, "False. It predicts the next token.")

    def test_a_complaint_about_another_line_does_not_undo_a_fix(self):
        llm = ScriptedLLM("False. It predicts the next token.", "LINE 1: vague -> be exact")
        writer = DialogueWriter(llm, punch_up=False)
        fixed = writer._fix_facts(_script(), ["Fact check — LINE 2: wrong -> right"], LOOSE, "sys")
        self.assertEqual(fixed.lines[1].text, "False. It predicts the next token.")

    def test_fixes_that_do_not_help_are_discarded(self):
        llm = ScriptedLLM("Exactly. A lookup table, obviously.", "LINE 2: still wrong -> right")
        writer = DialogueWriter(llm, punch_up=False)
        script = _script()
        self.assertIs(writer._fix_facts(script, ["Fact check — LINE 2: wrong -> right"], LOOSE, "sys"), script)


class UnreadableCodeTests(unittest.TestCase):

    def test_oversized_code_and_its_highlights_are_dropped(self):
        wide = "x = {" + ", ".join(f'"k{i}": {i}' for i in range(20)) + "}\ny = 1\nz = 2"
        script = DialogueScript("T", ["michael", "dwight"], "T", [DialogueLine("dwight", "neutral", "Hi.")] * 6,
                                [Visual("keypoint", "Start", 0), Visual("code", wide, 1),
                                 Visual("highlight", "1", 2), Visual("flow", "a\nb", 4, caption="c")])
        trimmed = DialogueWriter._without_unwanted_code(script, ScriptRequirements())
        self.assertEqual([v.kind for v in trimmed.visuals], ["keypoint", "flow"])
        self.assertEqual(len(script.visuals), 4)


if __name__ == "__main__":
    unittest.main()
