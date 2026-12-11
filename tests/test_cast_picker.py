"""Choosing the characters of a reel."""

import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

import main
from config.characters import CHARACTERS, DEFAULT_CAST, ROSTER
from core.cast_picker import ask_for_cast, menu, parse_cast
from core.dialogue_pipeline import DialogueReelPipeline
from core.script_model import DialogueScript


def _answering(*answers):
    """Pick from the menu by giving these answers in turn. Returns (the cast, what was printed)."""
    replies = iter(answers)
    with redirect_stdout(io.StringIO()) as printed:
        cast = ask_for_cast(ask=lambda prompt: next(replies))
    return cast, printed.getvalue()


class ParseCastTests(unittest.TestCase):

    def test_names_keep_their_order(self):
        self.assertEqual(parse_cast("Pam, michael"), ["pam", "michael"])
        self.assertEqual(parse_cast("jim dwight"), ["jim", "dwight"])

    def test_numbers_match_the_menu(self):
        keys = list(CHARACTERS)
        self.assertEqual(parse_cast("2,1"), [keys[1], keys[0]])
        for number, key in enumerate(keys, start=1):
            self.assertRegex(menu(), rf"{number}\. {key}\b")

    def test_bad_choices_are_clear_errors(self):
        for text in ("", "toby", "0", "99", "pam,pam", "jim,pam,oscar"):
            with self.assertRaises(ValueError, msg=text):
                parse_cast(text)


class TwoCharactersTests(unittest.TestCase):

    TRIO = ["jim", "pam", "oscar"]

    def test_a_new_reel_has_at_most_two(self):
        with self.assertRaisesRegex(ValueError, "at most 2"):
            DialogueReelPipeline().write_script("Caches", self.TRIO)

    def test_so_does_a_saved_script(self):
        script = DialogueScript("Caches", self.TRIO, "Caches", [])
        with self.assertRaisesRegex(ValueError, "at most 2"):
            DialogueReelPipeline().generate_reel(script=script)


class MenuTests(unittest.TestCase):

    def test_every_character_is_listed_once_under_a_show(self):
        listed = [member.key for members in ROSTER.values() for member in members]
        self.assertEqual(listed, list(CHARACTERS))
        self.assertEqual(len(listed), len(set(listed)))
        for show in ROSTER:
            self.assertIn(show, menu())

    def test_enter_picks_the_default(self):
        self.assertEqual(_answering("")[0], DEFAULT_CAST)

    def test_a_mistake_is_explained_and_asked_again(self):
        cast, printed = _answering("toby", "jim,pam")
        self.assertEqual(cast, ["jim", "pam"])
        self.assertIn("toby", printed)


class CommandLineTests(unittest.TestCase):

    def _choose(self, *arguments, at_a_terminal):
        args = main.build_parser().parse_args(["--topic", "Caches", *arguments])
        with mock.patch("main.ask_for_cast", return_value=["from", "menu"]), \
                mock.patch("main.sys.stdin.isatty", return_value=at_a_terminal):
            return main.choose_cast(args)

    def test_a_named_cast_skips_the_menu(self):
        self.assertEqual(self._choose("--cast", "oscar,creed", at_a_terminal=True), ["oscar", "creed"])

    def test_no_cast_shows_the_menu_only_when_someone_is_there(self):
        self.assertEqual(self._choose(at_a_terminal=True), ["from", "menu"])
        self.assertEqual(self._choose(at_a_terminal=False), DEFAULT_CAST)

    def test_monologue_mode_uses_its_voice(self):
        self.assertEqual(self._choose("--mode", "monologue", "--voice", "pam", at_a_terminal=True), ["pam"])


if __name__ == "__main__":
    unittest.main()
