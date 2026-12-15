"""
The last touches every script gets before it is voiced, whichever writer wrote it.

    tidy_cards              both of the next two, until every card is needed and none stays up too long
    without_unwanted_code   code the topic does not need, or too big for a phone, is dropped
    fill_visual_gaps        a stretch of lines under one card gets a card of its own
    ensure_opening_visual   something is on screen from the first frame
    refuse_leaked_markup    a script whose spoken text still holds tag text never reaches the voices
"""

import logging
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from core.script_model import DialogueScript, Visual
from core.script_parser import parse_visual_tag
from core.script_review import MAX_LINES_PER_VISUAL, ScriptRequirements, code_fits_a_phone, has_leaked_markup
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

VISUAL_ATTEMPTS = 3
GAP_FILL_PASSES = 2     # each pass halves every stretch that plays under one card

VISUAL_GAP_REQUEST = """\
These lines of the script all play under one on-screen card, which is too long
for a reel:

{lines}

Write ONE new VISUAL tag to show while they are spoken: what the viewer should
see to understand them. Prefer type="icons", "flow", "layers" or "keypoint" (drawn, always
correct); use type="image" only for an analogy. Same VISUAL rules as before.
Output only the VISUAL tag."""


def tidy_cards(llm: BaseChatModel, script: DialogueScript, req: ScriptRequirements,
               system_prompt: str) -> DialogueScript:
    """The script without code it should not show, and with a new card wherever one stays up too long."""
    script = without_unwanted_code(script, req)
    for _ in range(GAP_FILL_PASSES):
        if not script.visual_gaps(MAX_LINES_PER_VISUAL):
            break
        script = fill_visual_gaps(llm, script, system_prompt)
    return script


def without_unwanted_code(script: DialogueScript, req: ScriptRequirements) -> DialogueScript:
    """Drop code (and its highlights) although the topic has none, or that is too big for a phone;
    the visual-gap fill then gives those lines a new card."""
    trimmed = script.without_code(lambda code: not req.allow_code or not code_fits_a_phone(code))
    if len(trimmed.visuals) < len(script.visuals):
        log.warning(f"Dropped {len(script.visuals) - len(trimmed.visuals)} unwanted code card(s)")
    return trimmed


def fill_visual_gaps(llm: BaseChatModel, script: DialogueScript, system_prompt: str) -> DialogueScript:
    """Add one VISUAL in the middle of every stretch where a card stays up too long.

    Whole-script revisions kept missing this (docs/DECISIONS.md, D15), so each gap gets
    its own small request: "one VISUAL for these lines"."""
    for gap in reversed(script.visual_gaps(MAX_LINES_PER_VISUAL)):
        insert_at = gap.start + len(gap) // 2
        spoken = "\n".join(f"{script.lines[i].speaker}: {script.lines[i].text}" for i in gap)
        visual = _visual_for(llm, spoken, system_prompt)
        if visual is None:
            log.warning(f"Could not add a visual for lines {gap.start + 1}-{gap.stop}")
            continue
        visual.line_index = insert_at
        script.visuals.append(visual)
        log.info(f"Added a {visual.kind} visual at line {insert_at + 1} (lines {gap.start + 1}-{gap.stop} "
                 f"shared one card)")
    script.visuals.sort(key=lambda v: v.line_index)
    return script


def _visual_for(llm: BaseChatModel, spoken: str, system_prompt: str) -> Optional[Visual]:
    """A new card for these spoken lines, or None if the model never gives a usable one."""
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=VISUAL_GAP_REQUEST.format(lines=spoken))]
    for _ in range(VISUAL_ATTEMPTS):
        raw = (invoke_with_retry(llm, messages).content or "").strip()
        visual = parse_visual_tag(raw)
        if visual and visual.kind != "highlight":
            return visual
        log.info(f"  unusable visual: {raw[:200]!r}")
    return None


def ensure_opening_visual(script: DialogueScript) -> None:
    """The hook needs something on screen from the very first frame."""
    if not script.visuals or script.visuals[0].line_index > 0:
        script.visuals.insert(0, Visual("keypoint", script.title or script.topic, 0))


def refuse_leaked_markup(script: DialogueScript) -> None:
    """Voicing tag text would read it aloud: fail now, before minutes of TTS."""
    broken = [i + 1 for i, line in enumerate(script.lines) if has_leaked_markup(line.text)]
    if broken:
        raise ValueError(f"The LLM's script still has tag markup in the spoken text of lines {broken} "
                         f"after every revision. This model can't follow the format reliably; use a "
                         f"larger one (OLLAMA_MODEL_NAME in .env).")
