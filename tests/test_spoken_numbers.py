"""Numbers are voiced as words, and the speech check hears (or misses) every digit."""

import unittest

from services.spoken_numbers import cardinal, say_numbers
from services.word_aligner import _match_heard_words


class SayNumbersTests(unittest.TestCase):

    def test_ip_addresses_are_read_digit_by_digit(self):
        self.assertEqual(say_numbers("like 192.0.2.1."), "like one nine two dot zero dot two dot one.")
        self.assertEqual(say_numbers('type "8.8.8.8"'), 'type "eight dot eight dot eight dot eight"')

    def test_other_numbers_are_read_as_amounts(self):
        self.assertEqual(say_numbers("10,000 times"), "ten thousand times")
        self.assertEqual(say_numbers("3.5 seconds, 50% faster"), "three point five seconds, fifty percent faster")
        self.assertEqual(cardinal(1234), "one thousand two hundred thirty-four")
        self.assertEqual(cardinal(2_000_000), "two million")

    def test_words_with_digits_inside_are_left_alone(self):
        self.assertEqual(say_numbers("SHA256 and IPv4 and O(n2)"), "SHA256 and IPv4 and O(n2)")


class HeardNumberTests(unittest.TestCase):

    def heard(self, line, whisper_words):
        words = say_numbers(line).split()
        return _match_heard_words(words, whisper_words)[1], len(words)

    def test_a_correctly_spoken_ip_address_is_heard_in_full(self):
        heard, total = self.heard("try 8.8.8.8 now", [(0, 0.3, "try"), (0.3, 1.5, "8.8.8.8"), (1.5, 1.8, "now")])
        self.assertEqual(heard, total)

    def test_an_ip_address_whisper_splits_into_pieces_is_still_heard(self):
        heard, total = self.heard("like 192.0.2.1.", [(0, 0.3, "like"), (0.3, 0.8, "192"), (0.8, 1.0, " .0"),
                                                      (1.0, 1.2, " .2"), (1.2, 1.5, " .1.")])
        self.assertEqual(heard, total)

    def test_an_extra_octet_is_caught(self):
        heard, total = self.heard("like 8.8.8.8 now", [(0, 0.3, "like"), (0.3, 1.5, "8.8.8.8.8"), (1.5, 1.8, "now")])
        self.assertLess(heard, total)

    def test_a_garbled_ip_address_costs_one_word_per_digit(self):
        heard, total = self.heard("type 142.250.179.174 every time",
                                  [(0, 0.3, "type"), (0.3, 1.0, "142.250"), (1.0, 1.3, "every"), (1.3, 1.6, "time")])
        self.assertLessEqual(heard, total - 7)       # the missing "179.174" is 7 words, not 1


if __name__ == "__main__":
    unittest.main()
