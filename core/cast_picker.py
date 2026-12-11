"""Choosing who stars in a reel: typed on the command line, or picked from a menu in the terminal."""

import re
from typing import Callable, List

from config.characters import CHARACTERS, DEFAULT_CAST, ROSTER, check_cast_size


def parse_cast(text: str) -> List[str]:
    """Character keys from names ("michael, dwight") or menu numbers ("1 2"), in the order given."""
    cast = [_character_key(choice) for choice in re.split(r"[,\s]+", text.lower()) if choice]
    if not cast:
        raise ValueError("Pick at least one character, e.g. michael,dwight")
    if len(set(cast)) < len(cast):
        raise ValueError("Each character can only be picked once")
    check_cast_size(cast)
    return cast


def _character_key(choice: str) -> str:
    keys = list(CHARACTERS)
    if choice.isdecimal() and 1 <= int(choice) <= len(keys):
        return keys[int(choice) - 1]
    if choice in CHARACTERS:
        return choice
    raise ValueError(f"Unknown character '{choice}'. Choose from: {', '.join(keys)}")


def menu() -> str:
    """Every character, numbered, under the show they come from."""
    rows = []
    number = 0
    for show, members in ROSTER.items():
        rows.append(f"\n  {show}")
        for member in members:
            number += 1
            rows.append(f"  {number:>4}. {member.key:<9} {member.tagline}")
    return "\n".join(rows)


def ask_for_cast(ask: Callable[[str], str] = input) -> List[str]:
    """Show the menu and ask until the answer is a valid cast. Enter alone picks the default."""
    print(f"\nWho should be in the reel?\n{menu()}\n")
    print("Type two names or numbers: the first asks, the second explains. One alone narrates.")
    while True:
        answer = ask(f"Cast [{','.join(DEFAULT_CAST)}]: ").strip()
        if not answer:
            return list(DEFAULT_CAST)
        try:
            return parse_cast(answer)
        except ValueError as problem:
            print(f"  {problem}")
