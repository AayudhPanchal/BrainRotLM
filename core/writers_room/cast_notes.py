"""Who is in the reel, as the prompts of both rooms describe them."""

from typing import List

from config.characters import CHARACTERS


def personas(cast: List[str]) -> str:
    return "\n".join(f"- {CHARACTERS[key].persona}" for key in cast)


def roles(cast: List[str]) -> str:
    """Who asks and who explains."""
    asker = CHARACTERS[cast[0]].name
    if len(cast) == 1:
        return f"{asker} narrates alone, asking the viewer's questions aloud and answering them."
    explainers = " and ".join(CHARACTERS[key].name for key in cast[1:])
    return f"{asker} asks; {explainers} explains."


def asker_rule(cast: List[str]) -> str:
    """Tells a reviewer that the asker's mistakes are meant; nothing for a narrator."""
    if len(cast) == 1:
        return ""
    return (f"{CHARACTERS[cast[0]].name} is the ASKER (lines marked ASKER): their wrong guesses are "
            f"deliberate. Note one only if nobody corrects it.")
