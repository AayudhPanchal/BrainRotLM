"""QA report content and warnings."""

import os
import tempfile
import unittest

from core.reel_report import StageTimer, build_report
from core.script_model import DialogueLine, DialogueScript
from services.dialogue_audio import silent_preview
from services.dialogue_video import VisualCue


class ReportTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        lines = [DialogueLine("michael", "confused", "What is a queue?"),
                 DialogueLine("dwight", "proud", "First in, first out.")]
        self.script = DialogueScript("Queues", ["michael", "dwight"], "Queues", lines, [])
        self.audio = silent_preview(lines, os.path.join(self.tmp.name, "a.wav"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_summary_and_line_entries(self):
        self.audio.lines[1].qa = {"takes": 3, "words_per_second": 2.9, "junk_db": -30.0}
        cues = [VisualCue(0.0, self.audio.duration, "card.png")]
        report = build_report(self.script, self.audio, cues, {"voice": 1.0}, preview=False)
        self.assertEqual(report["summary"]["lines"], 2)
        self.assertEqual(report["summary"]["total_takes"], 4)
        self.assertEqual(report["lines"][1]["takes"], 3)
        self.assertEqual(report["visuals"][0]["card"], "card.png")

    def test_warnings_for_weak_lines_and_stale_visuals(self):
        self.audio.lines[0].match_ratio = 0.6
        self.audio.lines[1].qa = {"words_per_second": 4.8}
        cues = [VisualCue(0.0, 20.0, "card.png")]
        warnings = build_report(self.script, self.audio, cues, {}, preview=False)["warnings"]
        self.assertTrue(any("60% of words" in w for w in warnings))
        self.assertTrue(any("fast delivery" in w for w in warnings))
        self.assertTrue(any("stays on screen" in w for w in warnings))

    def test_stage_timer_records_even_on_error(self):
        timer = StageTimer()
        with self.assertRaises(ValueError):
            with timer("voice"):
                raise ValueError
        self.assertIn("voice", timer.seconds)


if __name__ == "__main__":
    unittest.main()
