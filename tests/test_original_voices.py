"""Voices cloned from the characters' recordings: the default source, manifests, the per-line
fallback chain, cache keys, and the reference-clip selection. No GPU, network or real audio:
the TTS model and the speaker model are stubbed out."""

import json
import os
import tempfile
import unittest
from collections import namedtuple
from unittest import mock

import numpy as np

from config.settings import SettingValidator
from core.reel_report import voice_fallback
from services import original_voices, qwen_tts_generator as tts, voice_prep
from services.line_cache import LineCache
from services.original_voices import ReferenceClip, VoiceManifest
from tests.test_voice_batching import SR, stub_reference, take

Line = namedtuple("Line", "speaker emotion text")


def manifest(threshold=0.7, clips=3) -> VoiceManifest:
    return VoiceManifest(voice="michael", threshold=threshold, speech_minutes=5.0, centroid=np.ones(4) / 2,
                         clips=[ReferenceClip(f"clip_{k}.wav", f"words {k}", 6.0, f"hash{k}") for k in range(1, clips + 1)])


class DefaultSourceTests(unittest.TestCase):

    def test_original_is_the_default_voice_source(self):
        self.assertEqual(SettingValidator(_env_file=None).VOICE_SOURCE, "original")

    def test_the_cli_defaults_to_original_and_offers_designed(self):
        import main
        parser = main.build_parser()
        self.assertEqual(parser.parse_args(["--topic", "x"]).voice_source, "original")
        self.assertEqual(parser.parse_args(["--topic", "x", "--voice-source", "designed"]).voice_source, "designed")


class ChainTests(unittest.TestCase):
    """Up to TAKES_PER_CLIP takes from the best clip, then the next clip, then the designed voice."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        stub_reference(self)
        self.vg = tts.VoiceGenerator(use_cache=True, voice_source="original")
        self.vg.cache = LineCache(self.tmp.name)
        self.vg._manifests = {"michael": manifest(threshold=0.7)}
        self.vg.speakers = mock.Mock(embed=lambda audio, sr: np.ones(4) / 2)
        self.calls = []

    def run_with(self, take_for, match_for):
        """take_for(reference) -> Take; match_for(reference) -> ECAPA similarity of that take."""
        matches = []        # the similarity of each recorded take, read back in order

        def fake_record(items, voice, reference, tier, rescue=False):
            self.calls.append(reference)
            matches.extend(match_for(reference) for _ in items)
            return [take_for(reference) for _ in items], SR

        with mock.patch.object(self.vg, "_record_takes", side_effect=fake_record), \
                mock.patch.object(tts, "similarity", side_effect=lambda a, b: matches.pop(0)):
            return self.vg.voice_lines([Line("michael", "neutral", "a line about DNS")])[0][3]

    def test_a_take_that_is_heard_and_sounds_right_is_accepted_from_the_best_clip(self):
        qa = self.run_with(lambda ref: take(), lambda ref: 0.8)
        self.assertEqual([(r.source, r.clip) for r in self.calls], [("original", 1)])
        self.assertEqual((qa["voice_source"], qa["ref_clip"], qa["speaker_similarity"]), ("original", 1, 0.8))
        self.assertIsNone(voice_fallback(qa))

    def test_a_wrong_sounding_voice_tries_the_next_clip_then_the_designed_voice(self):
        qa = self.run_with(lambda ref: take(), lambda ref: 0.5)
        sources = [(r.source, r.clip) for r in self.calls]
        self.assertEqual(sources, [("original", 1)] * tts.TAKES_PER_CLIP + [("original", 2)] * tts.TAKES_PER_CLIP
                         + [("designed", 0)])
        self.assertEqual(qa["voice_source"], "designed")
        self.assertIn("clips 1-2", qa["fallback_reason"])
        self.assertIn("designed voice", voice_fallback(qa))

    def test_the_transcript_must_match_too(self):
        qa = self.run_with(lambda ref: take(heard=0.4, n_words=10) if ref.source == "original" else take(),
                           lambda ref: 0.9)
        self.assertEqual(qa["voice_source"], "designed")

    def test_the_second_clip_can_save_the_line(self):
        qa = self.run_with(lambda ref: take(), lambda ref: 0.75 if ref.clip == 2 else 0.5)
        self.assertEqual((qa["voice_source"], qa["ref_clip"], qa["takes"]), ("original", 2, tts.TAKES_PER_CLIP + 1))

    def test_characters_without_recordings_use_the_designed_voice_and_say_so(self):
        self.vg._manifests = {"michael": None}
        qa = self.run_with(lambda ref: take(), lambda ref: 0.9)
        self.assertEqual([r.source for r in self.calls], ["designed"])
        self.assertEqual(qa["fallback_reason"], "no usable recordings of this character")
        self.assertIn("designed voice", voice_fallback(qa))

    def test_the_designed_source_never_reads_recordings(self):
        vg = tts.VoiceGenerator(voice_source="designed")
        self.assertIsNone(vg.manifest("michael"))
        self.assertEqual([r.source for r in vg.references("michael")], ["designed"])


class CacheKeyTests(unittest.TestCase):

    def setUp(self):
        stub_reference(self)

    def key(self, source, voice_manifest=None):
        vg = tts.VoiceGenerator(use_cache=False, voice_source=source)
        vg._manifests = {"michael": voice_manifest}
        return vg._cache_key(Line("michael", "neutral", "hello"))

    def test_the_key_names_the_voice_source_and_changes_with_it(self):
        self.assertNotEqual(self.key("original", manifest()), self.key("designed"))
        vg = tts.VoiceGenerator(use_cache=False, voice_source="original")
        vg._manifests = {"michael": manifest()}
        self.assertTrue(vg.reference_id("michael").startswith("original:michael:" + manifest().refs_hash))

    def test_the_key_changes_with_the_reference_clips_and_threshold(self):
        self.assertEqual(self.key("original", manifest()), self.key("original", manifest()))
        self.assertNotEqual(self.key("original", manifest()), self.key("original", manifest(threshold=0.6)))
        self.assertNotEqual(self.key("original", manifest()), self.key("original", manifest(clips=2)))

    def test_without_recordings_the_key_is_the_designed_one(self):
        self.assertEqual(self.key("original", None), self.key("designed"))


class ManifestTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.multiple(original_voices.settings, PRIVATE_REFS_DIR=os.path.join(self.tmp.name, "refs"),
                                      ORIGINALS_DIR=os.path.join(self.tmp.name, "originals"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_missing_manifest_means_no_recordings(self):
        self.assertIsNone(original_voices.load_manifest("michael"))

    def test_characters_with_a_recording_and_no_manifest_need_preparing(self):
        os.makedirs(os.path.join(self.tmp.name, "originals"))
        open(os.path.join(self.tmp.name, "originals", "michael.wav"), "wb").close()
        self.assertEqual(original_voices.needing_preparation(["michael", "dwight"]), ["michael"])

    def test_a_written_manifest_loads(self):
        folder = os.path.join(self.tmp.name, "refs", "michael")
        os.makedirs(folder)
        np.save(os.path.join(folder, "centroid.npy"), np.ones(4) / 2)
        with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"version": original_voices.MANIFEST_VERSION, "centroid": "centroid.npy", "threshold": 0.64,
                       "speech_minutes": 5.1, "clips": [{"file": "clip_1.wav", "text": "hi", "seconds": 6.0,
                                                          "sha256": "abc"}]}, f)
        loaded = original_voices.load_manifest("michael")
        self.assertEqual((len(loaded.clips), loaded.threshold, loaded.clips[0].text), (1, 0.64, "hi"))
        self.assertTrue(loaded.clips[0].path.endswith(os.path.join("michael", "clip_1.wav")))


class ReferenceSelectionTests(unittest.TestCase):
    """The pure steps of services/voice_prep.py, on made-up segments and embeddings."""

    @staticmethod
    def segment(start, end, embedding=None, confidence=0.8):
        return voice_prep.Segment(start, end, "words", confidence, embedding)

    def test_neighbouring_segments_join_into_3_to_12_second_windows(self):
        segments = [self.segment(0, 2), self.segment(2.3, 4.5), self.segment(10, 11), self.segment(11.2, 24)]
        windows = voice_prep.join_into_windows(segments)
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 4.5)])     # 1 s alone, 12.8 s too long

    def test_other_speakers_are_dropped(self):
        a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        segments = [self.segment(i, i + 2, a + 0.05 * i) for i in range(5)] + [self.segment(9, 11, b)]
        kept = voice_prep.main_voice(segments)
        self.assertEqual(len(kept), 5)
        self.assertNotIn(9, [s.start for s in kept])

    def test_the_threshold_is_the_5th_percentile_of_held_out_similarity(self):
        rng = np.random.default_rng(0)
        embeddings = [np.array([1.0, 0, 0]) + 0.2 * rng.standard_normal(3) for _ in range(40)]
        threshold, held_out = voice_prep.calibrate_threshold(embeddings)
        self.assertEqual(len(held_out), 40)
        self.assertAlmostEqual(threshold, float(np.percentile(held_out, 5)))
        self.assertGreaterEqual(sum(h >= threshold for h in held_out), 38)

    def test_the_best_windows_rank_high_on_similarity_snr_and_confidence(self):
        windows = [voice_prep.Window([self.segment(0, 4, confidence=c)], snr_db=snr, similarity=sim)
                   for c, snr, sim in [(0.9, 30, 0.9), (0.2, 5, 0.3), (0.8, 25, 0.8), (0.5, 15, 0.6)]]
        best = voice_prep.best_windows(windows, 2)
        self.assertEqual([w.similarity for w in best], [0.9, 0.8])


if __name__ == "__main__":
    unittest.main()
