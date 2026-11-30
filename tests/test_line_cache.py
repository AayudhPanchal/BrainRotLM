"""Per-line voice cache: round-trip, key sensitivity, corruption tolerance."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from services import line_cache
from services.line_cache import LineCache
from services.word_aligner import WordTiming


class LineCacheTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = LineCache(self.tmp.name)
        self.audio = (0.1 * np.sin(np.linspace(0, 100, 24000))).astype(np.float32)
        self.words = [WordTiming("hello", 0.1, 0.4), WordTiming("world", 0.5, 0.9)]

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip(self):
        key = LineCache.key("Hello world", "dwight", "proud", "ref1")
        self.cache.put(key, self.audio, 24000, self.words, {"takes": 2})
        audio, sr, words, qa = self.cache.get(key)
        self.assertEqual(sr, 24000)
        np.testing.assert_allclose(audio, self.audio, atol=1e-4)
        self.assertEqual(words, self.words)
        self.assertEqual(qa, {"takes": 2})

    def test_key_depends_on_everything_that_changes_the_audio(self):
        base = LineCache.key("Hello", "dwight", "proud", "ref1")
        self.assertNotEqual(base, LineCache.key("Hello!", "dwight", "proud", "ref1"))
        self.assertNotEqual(base, LineCache.key("Hello", "jim", "proud", "ref1"))
        self.assertNotEqual(base, LineCache.key("Hello", "dwight", "excited", "ref1"))
        self.assertNotEqual(base, LineCache.key("Hello", "dwight", "proud", "ref2"))
        with mock.patch.object(line_cache, "PROCESSING_VERSION", "next"):
            self.assertNotEqual(base, LineCache.key("Hello", "dwight", "proud", "ref1"))

    def test_miss_and_corrupt_entries_return_none(self):
        self.assertIsNone(self.cache.get("missing"))
        key = "corrupt"
        with open(os.path.join(self.tmp.name, f"{key}.wav"), "wb") as f:
            f.write(b"not audio")
        with open(os.path.join(self.tmp.name, f"{key}.json"), "w") as f:
            f.write("{}")
        self.assertIsNone(self.cache.get(key))

    def test_disabled_cache_never_stores(self):
        cache = LineCache(os.path.join(self.tmp.name, "off"), enabled=False)
        cache.put("k", self.audio, 24000, self.words, {})
        self.assertIsNone(cache.get("k"))


if __name__ == "__main__":
    unittest.main()
