"""
The last touches every script gets before it is voiced.

    ensure_opening_visual   something is on screen from the first frame
    refuse_leaked_markup    a script whose spoken text still holds tag text never reaches the voices
"""

from core.script_model import DialogueScript, Visual
from core.script_review import has_leaked_markup


def ensure_opening_visual(script: DialogueScript) -> None:
    """The hook needs something on screen from the very first frame."""
    if not script.visuals or script.visuals[0].line_index > 0:
        script.visuals.insert(0, Visual("keypoint", script.title or script.topic, 0))


def refuse_leaked_markup(script: DialogueScript) -> None:
    """Voicing tag text would read it aloud: fail now, before minutes of TTS."""
    broken = [i + 1 for i, line in enumerate(script.lines) if has_leaked_markup(line.text)]
    if broken:
        raise ValueError(f"The LLM's script still has tag markup in the spoken text of lines {broken}. This model "
                         f"can't follow the format reliably; use a larger one (OLLAMA_MODEL_NAME in .env).")
