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


def stub_reference(test):
    """No designed clip on disk: its id is the voice name and its 'clip' a placeholder."""
    for name, value in (("_designed_reference_id", staticmethod(lambda voice: voice)),
                        ("_prepare_reference", lambda self, voice: (f"{voice}.wav", "reference text"))):
        patcher = mock.patch.object(tts.VoiceGenerator, name, value)
        patcher.start()
        test.addCleanup(patcher.stop)


class VoiceLinesTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.vg = tts.VoiceGenerator(use_cache=True, voice_source="designed")
        self.vg.cache = LineCache(self.tmp.name)
        self.calls = []
        # The cache key normally includes the reference clip's size and date; no clip is needed here.
        stub_reference(self)

    def tearDown(self):
        self.tmp.cleanup()

    def run_with(self, lines, script):
        """script(call_number, items) -> list of Takes for that batch."""
        def fake_record(items, voice, reference, tier, rescue=False):
            self.calls.append((voice, tier, [text for text, _ in items], rescue))
            return script(len(self.calls), items), SR
        with mock.patch.object(self.vg, "_record_takes", side_effect=fake_record):
            return self.vg.voice_lines(lines)

    def test_lines_are_batched_by_voice_and_tier(self):
        lines = [Line("otto", "neutral", f"d{i}") for i in range(5)] + [Line("rex", "deadpan", "j0")]
        out = self.run_with(lines, lambda n, items: [take() for _ in items])
        self.assertEqual(len(out), 6)
        batches = [(v, t, len(texts)) for v, t, texts, _ in self.calls]
        self.assertIn(("otto", "normal", 4), batches)        # BATCH_SIZE cap
        self.assertIn(("otto", "normal", 1), batches)
        self.assertIn(("rex", "calm", 1), batches)

    def test_only_failing_lines_are_retaken(self):
        lines = [Line("otto", "neutral", "good"), Line("otto", "neutral", "bad")]

        def script(n, items):
            return [take(junk=0.0) if text == "bad" and n == 1 else take() for text, _ in items]

        out = self.run_with(lines, script)
        self.assertEqual(self.calls[1][2], ["bad"])
        self.assertEqual(out[1][3]["takes"], 2)
        self.assertEqual(out[0][3]["takes"], 1)

    def test_consistent_word_misses_stop_early(self):
        lines = [Line("otto", "neutral", "SYN SYN-ACK ACK")]
        self.run_with(lines, lambda n, items: [take(heard=0.5, n_words=10) for _ in items])
        self.assertEqual(len(self.calls), 2)   # second identical miss = recogniser limit, stop

    def test_catastrophic_take_switches_the_line_to_rescue_mode(self):
        lines = [Line("otto", "neutral", "So bigger input means bigger O?")]
        self.run_with(lines, lambda n, items: [take(heard=0.1, rate=1.0, n_words=6) if n == 1 else take()
                                               for _ in items])
        self.assertEqual([rescue for *_, rescue in self.calls], [False, True])

    def test_unintelligible_lines_stop_the_render_and_are_not_cached(self):
        lines = [Line("otto", "neutral", "garbled line here"), Line("otto", "neutral", "fine line")]
        with self.assertRaises(tts.VoicingError) as err:
            self.run_with(lines, lambda n, items: [take(heard=0.0, rate=1.0, n_words=6) if text.startswith("garbled")
                                                   else take() for text, _ in items])
        self.assertIn("line 1", str(err.exception))
        self.assertIsNone(self.vg.cache.get(self.vg._cache_key(lines[0])))
        self.assertIsNotNone(self.vg.cache.get(self.vg._cache_key(lines[1])))   # good lines kept

    def test_pace_only_failures_get_one_retake_and_never_rescue_mode(self):
        lines = [Line("otto", "neutral", "fast line here")]
        self.run_with(lines, lambda n, items: [take(rate=6.0) for _ in items])
        self.assertEqual(len(self.calls), tts.MAX_PACE_ONLY_TAKES)
        self.assertFalse(any(rescue for *_, rescue in self.calls))

    def test_missing_words_still_get_every_retake(self):
        lines = [Line("otto", "neutral", "a long mumbled line that keeps losing different words")]
        self.run_with(lines, lambda n, items: [take(heard=0.6 + 0.01 * n, n_words=10) for _ in items])
        self.assertGreater(len(self.calls), tts.MAX_PACE_ONLY_TAKES)

    def test_unchanged_lines_come_from_cache(self):
        lines = [Line("rex", "neutral", "hello there")]
        self.run_with(lines, lambda n, items: [take() for _ in items])
        self.calls.clear()
        out = self.run_with(lines, lambda n, items: [take() for _ in items])
        self.assertEqual(self.calls, [])
        self.assertTrue(out[0][3]["cached"])


if __name__ == "__main__":
    unittest.main()
