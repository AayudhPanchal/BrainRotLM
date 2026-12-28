"""
The Card maker: the title, and one on-screen card for every LINES_PER_CARD lines.

Each card is one small request for one kind of card, written from the plain lines it is shown with. The kinds
follow KINDS, so the screen keeps changing, and the painted picture comes early, with the situation.
"""

import logging
import re
from typing import List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from config.icons import available_icons
from core.script_model import DialogueScript, Visual
from core.script_parser import clean_spoken, parse_visual_tag
from core.script_review import WRITTEN_THINGS, ScriptRequirements
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

LINES_PER_CARD = 2
ATTEMPTS = 3
PLACEHOLDER = re.compile(r"\byour (?:headline|short line|title|caption|first step|second step|scene|search query)\b", re.I)
MAX_TITLE_WORDS = 6
KINDS = ("icons", "image", "flow", "keypoint", "flow", "icons", "keypoint")

TITLE_REQUEST = """\
Write the title of a short video that explains "{topic}" with this conversation:

{script}

At most 5 words, catchy and true. Write only the title."""

CARD_REQUEST = """\
A short video explains "{topic}". This is what is said:

{script}

Make the card that is on screen during these lines:

{lines}

{kind_rule}
It shows what these lines say and adds nothing to it. Write only the card, exactly in this form:
{form}"""

KIND_RULES = {
    "icons": "The card shows two or three emojis with a label of 1 to 3 words each. Use only these emojis: {icons}",
    "flow": "The card shows a process: 2 to {max_steps} steps in order, at most 5 words each, and a title of 2 to 5 words.",
    "keypoint": "The card shows a headline of at most 6 words, then one or two short lines of at most 6 words.",
    "image": ("The card is an illustration. Describe in 8 to 20 words one real scene from these lines: which person, "
              "where, doing what with which object. Nothing with writing on it, no names, nothing abstract. The caption says in 2 to 5 words what the viewer learns."),
    "search": "The card is a picture from the web. Write a search query of 3 to 5 words that ends in \"diagram\".",
}
FORMS = {
    "icons": '<VISUAL type="icons">\nemoji: label\nemoji: label\n</VISUAL>',
    "flow": '<VISUAL type="flow" caption="your title">\nyour first step\nyour second step\n</VISUAL>',
    "keypoint": '<VISUAL type="keypoint">\nyour headline\nyour short line\n</VISUAL>',
    "image": '<VISUAL type="image" caption="your caption">your scene</VISUAL>',
    "search": '<VISUAL type="image" caption="your caption">your search query</VISUAL>',
}


class CardMaker:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def title(self, plain: DialogueScript) -> str:
        """A short title, or the topic if the model's is too long."""
        answer = self._ask(TITLE_REQUEST.format(topic=plain.topic, script=_spoken(plain)))
        title = clean_spoken(answer.splitlines()[0]) if answer else ""
        return title if 0 < len(title.split()) <= MAX_TITLE_WORDS else plain.topic

    def cards(self, plain: DialogueScript, req: ScriptRequirements) -> List[Visual]:
        cards = []
        for number, start in enumerate(range(0, len(plain.lines), LINES_PER_CARD)):
            kind = KINDS[number % len(KINDS)]
            if kind == "image" and not req.allow_images:
                kind = "keypoint"
            card = self._card(plain, start, kind, req) or self._card(plain, start, "keypoint", req)
            if card is None:
                log.warning(f"No usable card for line {start + 1}; the card before it stays up")
                continue
            card.line_index = start
            cards.append(card)
        return cards

    def _card(self, plain: DialogueScript, start: int, kind: str, req: ScriptRequirements) -> Optional[Visual]:
        rule = "search" if kind == "image" and not req.generated_images else kind
        lines = "\n".join(line.text for line in plain.lines[start:start + LINES_PER_CARD])
        request = CARD_REQUEST.format(
            topic=plain.topic, script=_spoken(plain), lines=lines, form=FORMS[rule],
            kind_rule=KIND_RULES[rule].format(icons=" ".join(available_icons()), max_steps=min(4, req.max_diagram_steps)))
        for _ in range(ATTEMPTS):
            answer = self._ask(request)
            card = parse_visual_tag(answer)
            if card and card.kind == kind and _is_usable(card, req):
                return card
            log.info(f"  unusable {kind} card: {answer[:200]!r}")
        return None

    def _ask(self, request: str) -> str:
        return (invoke_with_retry(self.llm, [HumanMessage(content=request)]).content or "").strip()


def _is_usable(card: Visual, req: ScriptRequirements) -> bool:
    rows = card.content.splitlines()
    if PLACEHOLDER.search(f"{card.content} {card.caption}"):
        return False
    if card.kind == "flow":
        return len(rows) <= req.max_diagram_steps
    if card.kind == "icons":
        return len(rows) >= 2       # one icon leaves the card empty
    if card.kind == "image" and req.generated_images:
        return not WRITTEN_THINGS & set(re.findall(r"[a-z]+", card.content.lower()))    # painted writing is gibberish
    return True


def _spoken(plain: DialogueScript) -> str:
    return "\n".join(line.text for line in plain.lines)
