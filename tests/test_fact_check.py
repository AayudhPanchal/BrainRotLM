"""Fact check: finding parsing, fail-open, and its place in the writer's review."""

import unittest
from types import SimpleNamespace

from core.fact_check import FactChecker, parse_findings
from core.script_model import DialogueLine, DialogueScript


class StubLLM:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.calls = answer, error, 0

    def invoke(self, messages):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(content=self.answer)


SCRIPT = DialogueScript("Binary search", ["michael", "dwight"], "T",
                        [DialogueLine("michael", "confused", "Is it fast?"),
                         DialogueLine("dwight", "proud", "Yes, it runs in O of n squared.")])


class FactCheckTests(unittest.TestCase):

    def test_findings_are_parsed(self):
        answer = ("Here are the problems:\n- LINE 2: says O of n squared -> binary search is O of log n\n"
                  "VISUAL: caption says linear -> logarithmic\nSome chatter without format")
        findings = parse_findings(answer)
        self.assertEqual(len(findings), 2)
        self.assertIn("LINE 2", findings[0])

    def test_visuals_get_their_own_numbered_section(self):
        from core.fact_check import _numbered
        from core.script_model import Visual
        script = DialogueScript("t", ["michael", "dwight"], "T", list(SCRIPT.lines),
                                [Visual("keypoint", "Sorting is O(1)", 1)])
        text = _numbered(script)
        self.assertIn("ON-SCREEN TEXT", text)
        self.assertIn("VISUAL 1 [keypoint, shown at line 2]: Sorting is O(1)", text)

    def test_none_means_no_findings(self):
        self.assertEqual(FactChecker(StubLLM("NONE")).review(SCRIPT), [])

    def test_llm_failure_fails_open(self):
        self.assertEqual(FactChecker(StubLLM(error=RuntimeError("down"))).review(SCRIPT), [])

    def test_writer_runs_fact_check_only_when_structure_is_clean(self):
        from core.dialogue_writer import DialogueWriter
        from core.script_review import ScriptRequirements
        writer = DialogueWriter.__new__(DialogueWriter)
        writer.fact_checker = FactChecker(StubLLM("LINE 2: wrong -> right"))
        strict = ScriptRequirements(min_lines=12)
        self.assertNotIn("Fact check", " ".join(writer._review(SCRIPT, strict)))     # structure first
        self.assertEqual(writer.fact_checker.llm.calls, 0)
        loose = ScriptRequirements(min_lines=1, max_lines=5, min_words=1, max_words=99, min_visuals=0, max_visuals=9)
        issues = writer._review(SCRIPT, loose)
        self.assertTrue(issues and issues[0].startswith("Fact check"))


class FinalFactCheckTests(unittest.TestCase):

    def test_facts_are_checked_even_when_structure_issues_remain(self):
        from core.dialogue_writer import DialogueWriter
        from core.script_review import ScriptRequirements
        writer = DialogueWriter.__new__(DialogueWriter)
        writer.fact_checker = FactChecker(StubLLM("NONE"))
        result = writer._ensure_fact_checked(SCRIPT, ["Only 2 LINE tags: ADD 11 NEW LINE tags"], [],
                                             "t", ["michael", "dwight"], ScriptRequirements())
        self.assertIs(result, SCRIPT)
        self.assertEqual(writer.fact_checker.llm.calls, 1)


if __name__ == "__main__":
    unittest.main()
