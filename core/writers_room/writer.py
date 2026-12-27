"""
The Writer: the dialogue, written from the outline, in character and in the tag format the parser reads.

It also revises the whole script when the hard rules (core/script_review.py) find problems, such as
the length or how often a new card appears: those concern the script as a whole, not one line.
"""

import logging
from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config.characters import CHARACTERS
from core.script_model import DialogueScript
from core.script_parser import parse_dialogue
from core.writer_prompt import REVISION_REQUEST
from core.writers_room.outline import Outline
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

DRAFT_ATTEMPTS = 3
ASK_WORDS = 8           # the asker's question in each beat
ANSWER_WORDS = 14       # the answer: 5 beats of 8 + 14 words and a closing line fill a 45 s reel (122 words)

BRIEF = """\
Topic: {topic}

Write the script from this plan, beat by beat and in this order: {shape} Start a new VISUAL at each
beat, showing what the plan says is on screen. Never add a fact the plan does not have.

{outline}"""


def brief(topic: str, cast: List[str], outline: Outline) -> str:
    """What to write: the topic and its outline, with who asks and who answers."""
    asker = CHARACTERS[cast[0]].name
    lines = 2 * len(outline.beats) + 1
    if len(cast) == 1:
        shape = (f"in each beat {asker} asks the question aloud, as the viewer would (one line, at most "
                 f"{ASK_WORDS} words), then answers it in plain words (one line, at most {ANSWER_WORDS} words)")
    else:
        shape = (f"in each beat {asker} asks the question in their own way (one line, at most {ASK_WORDS} words), "
                 f"then {CHARACTERS[cast[1]].name} answers with the fact in plain words, in their own way (one "
                 f"line, at most {ANSWER_WORDS} words)")
    shape += (f"; then one closing line that pays off the first one. That is exactly {lines} lines.")
    return BRIEF.format(topic=topic, shape=shape, outline=outline.as_text())


class Writer:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def draft(self, system_prompt: str, brief_text: str, topic: str, cast: List[str]) -> DialogueScript:
        """The first draft; asked again only if the model returns no usable dialogue."""
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=brief_text)]
        for attempt in range(1, DRAFT_ATTEMPTS + 1):
            log.info(f"Writing dialogue for '{topic}' (draft {attempt})...")
            script = parse_dialogue(self._ask(messages), topic, cast)
            if script.lines:
                return script
            log.warning("The model returned no usable dialogue, retrying...")
        raise RuntimeError("The model did not return a usable dialogue. Try again or use a stronger model.")

    def revise(self, system_prompt: str, brief_text: str, script: DialogueScript,
               issues: List[str]) -> Optional[DialogueScript]:
        """The whole script again with `issues` fixed, or None if the model returns nothing usable."""
        notes = REVISION_REQUEST.format(issues="\n".join(f"- {issue}" for issue in issues))
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=brief_text),
                    AIMessage(content=script.to_markup()), HumanMessage(content=notes)]
        revised = parse_dialogue(self._ask(messages), script.topic, script.cast)
        return revised if revised.lines else None

    def _ask(self, messages) -> str:
        return (invoke_with_retry(self.llm, messages).content or "").strip()
