"""Audio layer: word alignment and the voice clean-up chain (synthetic signals, no models)."""

import unittest

import numpy as np

from services import audio_cleanup as ac
from services.word_aligner import WordTiming, align

SR = 24000


def tone(seconds, freq=220.0, amp=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(SR * seconds), dtype=np.float32)


def rms_db(x):
    return 20 * np.log10(max(float(np.sqrt(np.mean(x ** 2))), 1e-9))


class AlignTests(unittest.TestCase):

    def test_exact_match_uses_whisper_times(self):
        words, ratio = align("Hello big world", [(0.0, 0.4, "Hello"), (0.5, 0.7, "big"), (0.8, 1.2, "world.")], 1.5)
        self.assertEqual(ratio, 1.0)
        self.assertEqual([(w.start, w.end) for w in words], [(0.0, 0.4), (0.5, 0.7), (0.8, 1.2)])

    def test_missed_words_are_interpolated_and_monotonic(self):
        words, ratio = align("one two three four", [(0.0, 0.3, "one"), (1.0, 1.3, "four")], 1.5)
        self.assertEqual(len(words), 4)
        self.assertEqual(ratio, 0.5)
        starts = [w.start for w in words]
        self.assertEqual(starts, sorted(starts))
        self.assertTrue(0.3 <= words[1].start < words[2].start < 1.0)

    def test_different_tokenisation_still_counts_as_heard(self):
        heard = [(0.0, 0.3, "ultra"), (0.3, 0.6, "-fast"), (0.6, 1.0, "caches.")]
        words, ratio = align("ultra-fast caches.", heard, 1.2)
        self.assertEqual(ratio, 1.0)
        self.assertEqual((words[0].start, words[0].end), (0.0, 0.6))

    def test_spelled_numbers_match_whisper_digits(self):
        heard = [(0.0, 0.3, "port"), (0.3, 0.8, "5,000,"), (0.9, 1.1, "port"), (1.1, 1.4, "80.")]
        _, ratio = align("port five thousand, port eighty.", heard, 1.6)
        self.assertEqual(ratio, 1.0)

    def test_a_hundred_thousand_split_by_whisper_counts_as_heard(self):
        heard = [(0.0, 0.3, " About"), (0.3, 0.8, " 100"), (0.8, 1.2, ",000."), (1.3, 1.6, " Done.")]
        words, ratio = align("About a hundred thousand. Done.", heard, 1.8)
        self.assertEqual(ratio, 1.0)
        self.assertAlmostEqual(words[3].end, 1.2)

    def test_homophones_count_as_heard(self):
        heard = [(0.0, 0.3, "sin,"), (0.3, 0.6, "sin-ack,"), (0.6, 0.9, "ack."), (1.0, 1.3, "beat"), (1.3, 1.6, "farm.")]
        _, ratio = align("SYN, SYN-ACK, ACK. beet farm.", heard, 1.8)
        self.assertEqual(ratio, 1.0)

    def test_vowel_slip_across_a_span_counts_as_heard(self):
        heard = [(0.0, 0.2, "get"), (0.2, 0.3, "me"), (0.3, 0.6, "fast"), (0.6, 0.9, "-forward"), (0.9, 1.2, "main.")]
        _, ratio = align("Git may fast-forward main.", heard, 1.4)
        self.assertEqual(ratio, 1.0)

    def test_sounds_alike_rejects_real_word_errors(self):
        from services.word_aligner import spans_sound_alike
        for a, b in [("line", "lane"), ("stack", "stick"), ("cache", "cat")]:
            self.assertFalse(spans_sound_alike([a], [b]), (a, b))

    def test_glossary_keeps_only_jargon(self):
        from services.word_aligner import glossary
        self.assertEqual(glossary("Server sends SYN-ACK on port 80, a diverging path."), "SYN-ACK, 80, diverging")

    def test_best_alignment_keeps_the_better_transcript(self):
        from unittest import mock
        from services import word_aligner
        plain = [(0.0, 0.3, "CPU"), (0.3, 0.6, "probes"), (0.6, 0.9, "L,"), (0.9, 1.0, "one")]
        primed = [(0.0, 0.3, "CPU"), (0.3, 0.6, "probes"), (0.6, 0.9, "L1")]
        fake = lambda audio, sr, prompt="": primed if prompt else plain
        with mock.patch.object(word_aligner, "transcribe_words", side_effect=fake):
            _, ratio = word_aligner.best_alignment("CPU probes L1", tone(1.0), SR)
        self.assertEqual(ratio, 1.0)
        worse_primed = lambda audio, sr, prompt="": primed[:1] if prompt else primed
        with mock.patch.object(word_aligner, "transcribe_words", side_effect=worse_primed):
            _, ratio = word_aligner.best_alignment("CPU probes L1", tone(1.0), SR)
        self.assertEqual(ratio, 1.0)   # priming that drops words never wins

    def test_different_words_are_still_missed(self):
        _, ratio = align("the cache line", [(0.0, 0.3, "the"), (0.3, 0.6, "cat"), (0.6, 0.9, "line")], 1.0)
        self.assertLess(ratio, 1.0)

    def test_no_transcript_spreads_evenly(self):
        words, ratio = align("a b c", [], 3.0)
        self.assertEqual(ratio, 0.0)
        self.assertAlmostEqual(words[-1].end, 3.0, places=3)


class CleanupTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.speech = np.concatenate([silence(0.5), tone(1.0), silence(0.6), tone(1.0), silence(0.5)])
        self.noisy = self.speech + 0.01 * rng.standard_normal(len(self.speech)).astype(np.float32)
        self.words = [WordTiming("a", 0.5, 1.5), WordTiming("b", 2.1, 3.1)]

    def test_reduce_noise_lowers_the_noise_floor_in_pauses(self):
        pause = slice(int(SR * 1.6), int(SR * 2.0))
        cleaned = ac.reduce_noise(self.noisy, SR)
        self.assertLess(rms_db(cleaned[pause]), rms_db(self.noisy[pause]) - 10)
        speech = slice(int(SR * 0.7), int(SR * 1.3))
        self.assertAlmostEqual(rms_db(cleaned[speech]), rms_db(self.noisy[speech]), delta=1.5)

    def test_gate_pauses_attenuates_between_words_only(self):
        gated = ac.gate_pauses(self.noisy, SR, self.words)
        self.assertLess(rms_db(gated[int(SR * 1.75):int(SR * 1.85)]), rms_db(self.noisy[int(SR * 1.75):int(SR * 1.85)]) - 15)
        self.assertAlmostEqual(rms_db(gated[int(SR * 0.8):int(SR * 1.2)]), rms_db(self.noisy[int(SR * 0.8):int(SR * 1.2)]), delta=0.5)

    def test_match_loudness_hits_target_without_clipping(self):
        out = ac.match_loudness(self.speech * 0.1, SR, self.words, target_db=-20.0)
        speech = np.concatenate([out[int(SR * 0.5):int(SR * 1.5)], out[int(SR * 2.1):int(SR * 3.1)]])
        self.assertAlmostEqual(rms_db(speech), -20.0, delta=0.5)
        self.assertLessEqual(float(np.max(np.abs(ac.match_loudness(self.speech, SR, self.words, 0.0)))), 1.0)

    def test_artifact_level_flags_a_sound_inside_a_pause(self):
        clean_level = ac.artifact_level(self.speech, SR, self.words)
        with_burst = self.speech.copy()
        burst = slice(int(SR * 1.75), int(SR * 1.85))
        with_burst[burst] = tone(0.1, 900, 0.3)
        self.assertLess(clean_level, -40)
        self.assertGreater(ac.artifact_level(with_burst, SR, self.words), -5)

    def test_artifact_level_allows_the_decay_of_the_last_word(self):
        tail = self.speech.copy()
        decay = slice(int(SR * 3.2), int(SR * 3.35))   # 0.1-0.25 s after the last word ends
        tail[decay] = tone(0.15, 300, 0.2)
        self.assertLess(ac.artifact_level(tail, SR, self.words), -40)
        early = self.speech.copy()
        early[int(SR * 0.2):int(SR * 0.35)] = tone(0.15, 300, 0.2)   # stray sound before the first word
        self.assertGreater(ac.artifact_level(early, SR, self.words), -10)

    def test_clean_reference_pads_with_silence(self):
        ref = ac.clean_reference(tone(2.0), SR, head=0.25, tail=0.7)
        self.assertEqual(len(ref), int(SR * 2.0) + int(SR * 0.25) + int(SR * 0.7))
        self.assertEqual(float(np.max(np.abs(ref[-int(SR * 0.6):]))), 0.0)

    def test_natural_pace_slows_fast_speech_and_scales_timings(self):
        words = [WordTiming(f"w{i}", i * 0.2, i * 0.2 + 0.18) for i in range(10)]  # 5 words/s
        audio = tone(2.0)
        out, new_words = ac.natural_pace(audio, SR, words, max_rate=3.6, max_slowdown=0.85)
        self.assertGreater(len(out), len(audio) * 1.1)
        self.assertAlmostEqual(new_words[-1].end / words[-1].end, 1 / 0.85, places=3)

    def test_natural_pace_leaves_normal_speech_alone(self):
        words = [WordTiming(f"w{i}", i * 0.4, i * 0.4 + 0.3) for i in range(5)]  # 2.5 words/s
        audio = tone(2.0)
        out, new_words = ac.natural_pace(audio, SR, words)
        self.assertIs(out, audio)
        self.assertEqual(new_words, words)


if __name__ == "__main__":
    unittest.main()
