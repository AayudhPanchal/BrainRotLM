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

BRIEF = """\
Topic: {topic}

Write the script from this plan, beat by beat and in this order. In each beat, {asking} and
{answering}. Start a new VISUAL at each beat, showing what the plan says is on screen. Add reactions
and jokes where they fit, but never a fact the plan does not have, and end on a punchline.

{outline}"""


def brief(topic: str, cast: List[str], outline: Outline) -> str:
    """What to write: the topic and its outline, with who asks and who answers."""
    asker = CHARACTERS[cast[0]].name
    if len(cast) == 1:
        asking = f"{asker} asks the question aloud, as the viewer would"
        answering = "answers it in character, in plain words"
    else:
        asking = f"{asker} asks the question in their own words and character"
        answering = f"{CHARACTERS[cast[1]].name} answers with the fact in plain words, in character"
    return BRIEF.format(topic=topic, asking=asking, answering=answering, outline=outline.as_text())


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
