"""Fact check: structured verdicts, fail-open, and its place in the writer's review."""

import unittest

from core.fact_check import FactChecker, real_problems
from core.script_model import DialogueLine, DialogueScript
from tests.fake_llm import NO_FINDINGS, ScriptedLLM, findings


SCRIPT = DialogueScript("Binary search", ["rex", "otto"], "T",
                        [DialogueLine("rex", "confused", "Is it fast?"),
                         DialogueLine("otto", "proud", "Yes, because it always runs in O of n squared.")])


class FactCheckTests(unittest.TestCase):

    def test_findings_become_editor_notes(self):
        verdict = findings(("LINE", 2, "says O of n squared", "binary search is O of log n"),
                           ("VISUAL", 1, "caption says linear", "logarithmic"))
        llm = ScriptedLLM(verdict)
        notes = FactChecker(llm).review(SCRIPT)
        self.assertEqual(notes, ["Fact check — LINE 2: says O of n squared -> binary search is O of log n",
                                 "Fact check — VISUAL 1: caption says linear -> logarithmic"])

    def test_visuals_get_their_own_numbered_section(self):
        from core.script_model import numbered_for_review
        from core.script_model import Visual
        script = DialogueScript("t", ["rex", "otto"], "T", list(SCRIPT.lines),
                                [Visual("keypoint", "Sorting is O(1)", 1)])
        text = numbered_for_review(script)
        self.assertIn("ON-SCREEN TEXT", text)
        self.assertIn("VISUAL 1 [keypoint, shown at line 2]: Sorting is O(1)", text)

    def test_none_means_no_findings(self):
        self.assertEqual(FactChecker(ScriptedLLM(NO_FINDINGS)).review(SCRIPT), [])

    def test_llm_failure_fails_open(self):
        self.assertEqual(FactChecker(ScriptedLLM(error=RuntimeError("down"))).review(SCRIPT), [])

    def test_writer_runs_fact_check_only_when_structure_is_clean(self):
        from core.dialogue_writer import DialogueWriter
        from core.script_review import ScriptRequirements
        writer = DialogueWriter.__new__(DialogueWriter)
        writer.fact_checker = FactChecker(ScriptedLLM(findings(("LINE", 2, "wrong", "right"))))
        strict = ScriptRequirements(min_lines=12)
        self.assertNotIn("Fact check", " ".join(writer._review(SCRIPT, strict)))     # structure first
        self.assertEqual(writer.fact_checker.llm.calls, 0)
        loose = ScriptRequirements(min_lines=1, max_lines=5, min_words=1, max_words=99, min_visuals=0, max_visuals=9)
        issues = writer._review(SCRIPT, loose)
        self.assertTrue(issues and issues[0].startswith("Fact check"))


class ReviewerInputTests(unittest.TestCase):

    def test_findings_that_say_the_item_is_fine_are_dropped(self):
        verdict = findings(("VISUAL", 3, "Predicts next word", "This is correct and not misleading."),
                           ("LINE", 8, "That's what she said.", "This is a joke and not a technical explanation."),
                           ("LINE", 12, "Sometimes wrong", "This is correct, but could be more precise."),
                           ("LINE", 2, "O of n squared", "binary search is O of log n"))
        self.assertEqual(len(real_problems(verdict)), 1)

    def test_asker_lines_are_marked_and_pictures_only_show_their_caption(self):
        from core.script_model import numbered_for_review
        from core.script_model import Visual
        script = DialogueScript("Binary search", ["rex", "otto"], "T", list(SCRIPT.lines),
                                [Visual("image", "a giant brain made of letters", 0, caption="Halving the list"),
                                 Visual("image", "a librarian robot", 1)])
        text = numbered_for_review(script)
        self.assertIn("LINE 1 rex (ASKER)", text)
        self.assertNotIn("otto (ASKER)", text)
        self.assertIn("caption of an illustration: Halving the list", text)
        self.assertNotIn("giant brain", text)
        self.assertNotIn("librarian", text)


class CodeLayoutTests(unittest.TestCase):

    def test_code_keeps_its_line_breaks_for_the_reviewer(self):
        from core.script_model import numbered_for_review
        from core.script_model import Visual
        code = "model = load()\nprint(model.predict(text))"
        script = DialogueScript("T", ["rex", "otto"], "T", list(SCRIPT.lines), [Visual("code", code, 1)])
        text = numbered_for_review(script)
        self.assertIn(code, text)
        self.assertNotIn(" | ", text)


class FinalFactCheckTests(unittest.TestCase):

    def test_facts_are_checked_even_when_structure_issues_remain(self):
        from core.dialogue_writer import DialogueWriter
        from core.script_review import ScriptRequirements
        writer = DialogueWriter.__new__(DialogueWriter)
        writer.fact_checker = FactChecker(ScriptedLLM(NO_FINDINGS))
        result = writer._ensure_fact_checked(SCRIPT, ["Only 2 LINE tags: ADD 11 NEW LINE tags"], False,
                                             ScriptRequirements(), "system")
        self.assertIs(result, SCRIPT)
        self.assertEqual(writer.fact_checker.llm.calls, 1)

    def test_a_clean_script_whose_visuals_changed_is_checked_again(self):
        from core.dialogue_writer import DialogueWriter
        from core.script_review import ScriptRequirements
        writer = DialogueWriter.__new__(DialogueWriter)
        writer.fact_checker = FactChecker(ScriptedLLM(NO_FINDINGS))
        writer._ensure_fact_checked(SCRIPT, [], False, ScriptRequirements(), "system")
        writer._ensure_fact_checked(SCRIPT, [], True, ScriptRequirements(), "system")
        self.assertEqual(writer.fact_checker.llm.calls, 1)


if __name__ == "__main__":
    unittest.main()
