"""How the characters get on with each other. The script writer plays these dynamics in every reel,
so a pair behaves the same way from one reel to the next."""

from itertools import combinations
from typing import Dict, FrozenSet, List

RELATIONSHIPS: Dict[FrozenSet[str], str] = {
    frozenset(("michael", "dwight")): (
        "Dwight craves Michael's approval but cannot let a wrong fact stand. Michael enjoys the "
        "loyalty, ignores the correction, then claims the idea as his own."),
    frozenset(("michael", "jim")): (
        "Michael thinks they are best friends. Jim humours him and steers him to the right answer."),
    frozenset(("michael", "pam")): (
        "Pam manages Michael gently, rewording things until he gets them. He overshares."),
    frozenset(("michael", "oscar")): (
        "Oscar explains things as if to a child. Michael asks him to go simpler still."),
    frozenset(("jim", "dwight")): (
        "Desk rivals. Jim feeds Dwight absurd premises with a straight face; Dwight takes them seriously."),
    frozenset(("jim", "pam")): (
        "Partners in crime: they finish each other's bits and quietly enjoy everyone's confusion."),
    frozenset(("pam", "dwight")): (
        "Unlikely allies. Pam is kind to Dwight, and he respects her more than he admits."),
    frozenset(("oscar", "dwight")): (
        "They compete to be the smartest in the room and nitpick each other's wording."),
    frozenset(("jim", "oscar")): (
        "Jim baits Oscar into over-explaining, then thanks him far too sincerely."),
    frozenset(("pam", "oscar")): (
        "They get along. Pam turns Oscar's lecture into one simple picture."),
    frozenset(("michael", "creed")): (
        "Michael finds Creed unnerving and changes the subject whenever Creed starts a story."),
    frozenset(("dwight", "creed")): (
        "Dwight suspects Creed of everything and interrogates him; Creed casually confesses to worse."),
    frozenset(("jim", "creed")): (
        "Jim cannot resist asking Creed one more question, and always regrets it."),
}


def relationship_notes(cast: List[str]) -> List[str]:
    """One note for each pair in the cast whose dynamic is known."""
    pairs = (frozenset(pair) for pair in combinations(cast, 2))
    return [RELATIONSHIPS[pair] for pair in pairs if pair in RELATIONSHIPS]
