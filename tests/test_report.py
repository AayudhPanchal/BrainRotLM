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
        lines = [DialogueLine("rex", "confused", "What is a queue?"),
                 DialogueLine("otto", "proud", "First in, first out.")]
        self.script = DialogueScript("Queues", ["rex", "otto"], "Queues", lines, [])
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

    def test_every_voiced_line_passes_or_is_logged_as_a_fallback(self):
        self.audio.lines[0].qa = {"passed_qa": True, "mode": "clone", "takes": 1}
        self.audio.lines[1].qa = {"passed_qa": False, "mode": "clone", "takes": 4, "words_heard": 0.8,
                                  "words_per_second": 2.5, "junk_db": -30.0}
        report = build_report(self.script, self.audio, [], {}, preview=False)
        self.assertEqual((report["summary"]["voiced_lines"], report["summary"]["passed_qa"],
                          report["summary"]["voice_fallbacks"]), (2, 1, 1))
        self.assertTrue(any("Line 2" in w and "voice fallback, best of 4 takes" in w and "heard 80%" in w
                            for w in report["warnings"]))

    def test_a_take_kept_below_the_voice_threshold_is_a_fallback_not_a_pass(self):
        self.audio.lines[0].qa = {"passed_qa": True, "mode": "clone", "requested_source": "original",
                                  "voice_source": "original", "ref_clip": 1}
        self.audio.lines[1].qa = {"passed_qa": True, "mode": "clone", "requested_source": "original",
                                  "voice_source": "original", "ref_clip": 2, "below_voice_threshold": True,
                                  "fallback_reason": "no take passed both Whisper and the voice check"}
        summary = build_report(self.script, self.audio, [], {}, preview=False)["summary"]
        self.assertEqual((summary["passed_qa"], summary["voice_fallbacks"], summary["lines_from_recordings"]), (1, 1, 2))

    def test_rescue_mode_is_a_fallback_even_when_the_take_passed(self):
        self.audio.lines[0].qa = {"passed_qa": True, "mode": "rescue", "takes": 3}
        report = build_report(self.script, self.audio, [], {}, preview=False)
        self.assertEqual(report["summary"]["passed_qa"], 0)
        self.assertTrue(any("rescue mode" in w for w in report["warnings"]))

    def test_report_file_accepts_numpy_values(self):
        import json
        import numpy as np
        from core.reel_report import write_report
        self.audio.lines[0].qa = {"passed_qa": np.bool_(True), "junk_db": np.float32(-20.5)}
        path = write_report(os.path.join(self.tmp.name, "reel.mp4"), self.script, self.audio, [], {}, False)
        with open(path, encoding="utf-8") as f:
            self.assertIs(json.load(f)["lines"][0]["passed_qa"], True)

    def test_stage_timer_records_even_on_error(self):
        timer = StageTimer()
        with self.assertRaises(ValueError):
            with timer("voice"):
                raise ValueError
        self.assertIn("voice", timer.seconds)


if __name__ == "__main__":
    unittest.main()
