"""Batching, retakes and caching in VoiceGenerator.voice_lines (TTS model stubbed out)."""

import tempfile
import unittest
from collections import namedtuple
from unittest import mock

import numpy as np

from services import qwen_tts_generator as tts
from services.line_cache import LineCache
from services.word_aligner import WordTiming

Line = namedtuple("Line", "speaker emotion text")
SR = 24000


def take(heard=1.0, rate=3.0, junk=-40.0, n_words=3):
    words = [WordTiming("w", 0.4 * k, 0.4 * k + 0.3) for k in range(n_words)]
    return tts.Take(audio=np.zeros(SR, dtype=np.float32), words=words,
                    words_heard=heard, rate=rate, artifact_db=junk)


class VoiceLinesTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.vg = tts.VoiceGenerator(use_cache=True)
        self.vg.cache = LineCache(self.tmp.name)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def run_with(self, lines, script):
        """script(call_number, items) -> list of Takes for that batch."""
        def fake_record(items, voice, tier, rescue=False):
            self.calls.append((voice, tier, [text for text, _ in items], rescue))
            return script(len(self.calls), items), SR
        with mock.patch.object(self.vg, "_record_takes", side_effect=fake_record):
            return self.vg.voice_lines(lines)

    def test_lines_are_batched_by_voice_and_tier(self):
        lines = [Line("dwight", "neutral", f"d{i}") for i in range(5)] + [Line("jim", "deadpan", "j0")]
        out = self.run_with(lines, lambda n, items: [take() for _ in items])
        self.assertEqual(len(out), 6)
        batches = [(v, t, len(texts)) for v, t, texts, _ in self.calls]
        self.assertIn(("dwight", "normal", 4), batches)        # BATCH_SIZE cap
        self.assertIn(("dwight", "normal", 1), batches)
        self.assertIn(("jim", "calm", 1), batches)

    def test_only_failing_lines_are_retaken(self):
        lines = [Line("dwight", "neutral", "good"), Line("dwight", "neutral", "bad")]

        def script(n, items):
            return [take(junk=0.0) if text == "bad" and n == 1 else take() for text, _ in items]

        out = self.run_with(lines, script)
        self.assertEqual(self.calls[1][2], ["bad"])
        self.assertEqual(out[1][3]["takes"], 2)
        self.assertEqual(out[0][3]["takes"], 1)

    def test_consistent_word_misses_stop_early(self):
        lines = [Line("dwight", "neutral", "SYN SYN-ACK ACK")]
        self.run_with(lines, lambda n, items: [take(heard=0.5, n_words=10) for _ in items])
        self.assertEqual(len(self.calls), 2)   # second identical miss = recogniser limit, stop

    def test_catastrophic_take_switches_the_line_to_rescue_mode(self):
        lines = [Line("creed", "neutral", "So bigger input means bigger O?")]
        self.run_with(lines, lambda n, items: [take(heard=0.1, rate=1.0, n_words=6) if n == 1 else take()
                                               for _ in items])
        self.assertEqual([rescue for *_, rescue in self.calls], [False, True])

    def test_unintelligible_lines_stop_the_render_and_are_not_cached(self):
        lines = [Line("creed", "neutral", "garbled line here"), Line("dwight", "neutral", "fine line")]
        with self.assertRaises(tts.VoicingError) as err:
            self.run_with(lines, lambda n, items: [take(heard=0.0, rate=1.0, n_words=6) if text.startswith("garbled")
                                                   else take() for text, _ in items])
        self.assertIn("line 1", str(err.exception))
        self.assertIsNone(self.vg.cache.get(self.vg._cache_key(lines[0])))
        self.assertIsNotNone(self.vg.cache.get(self.vg._cache_key(lines[1])))   # good lines kept

    def test_pace_only_failures_never_switch_to_rescue_mode(self):
        lines = [Line("dwight", "neutral", "fast line here")]
        self.run_with(lines, lambda n, items: [take(rate=6.0) for _ in items])
        self.assertEqual(len(self.calls), 4)
        self.assertFalse(any(rescue for *_, rescue in self.calls))

    def test_unchanged_lines_come_from_cache(self):
        lines = [Line("jim", "neutral", "hello there")]
        self.run_with(lines, lambda n, items: [take() for _ in items])
        self.calls.clear()
        out = self.run_with(lines, lambda n, items: [take() for _ in items])
        self.assertEqual(self.calls, [])
        self.assertTrue(out[0][3]["cached"])


if __name__ == "__main__":
    unittest.main()
