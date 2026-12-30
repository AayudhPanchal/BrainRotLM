"""
The Explainer: the fact sheet as a short explanation in plain words, for someone who knows nothing about the topic.

Everything after it only changes the form (a conversation, then the characters' tone), so what the reel
teaches is settled here, while it is still a few short sentences.
"""

import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from core.writers_room.research import FactSheet
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

ATTEMPTS = 4
NOTES = ["Example", "Problem", "Step 1", "Step 2", "Step 3", "Name", "Catch"]
LONGEST_NOTE = 45       # words; a longer note is the model correcting itself in the middle of it

# Free text, not JSON: made to fill in fields, a 4B model answers "using a phone app" and "slow loading" (D70).
REQUEST = """\
You explain things to people who know nothing about them. Explain "{topic}".

These facts are true. Never contradict them; use only the ones you need:
{facts}

Explain it by following ONE small example from start to finish, the way a good teacher does. Take the most typical
place where the real thing happens, such as a popular website or a phone; never a comparison with something else. Use actual
names, things or small numbers, and keep the same ones in every note. The steps must show exactly what the Name note
says, not an easier way to do it. The person in the example is "you".{list_rule}

Write exactly these notes, each one or two short sentences in everyday words:
Example: what you want to do, with the actual names, things or numbers.
Problem: what goes wrong or takes long in this example without it. If the topic is itself a problem or something in
nature, say what people notice.
Step 1: what happens first in this example, and why.
Step 2: what happens because of step 1.
Step 3: what happens because of step 2, and how it ends.
Name: what this is called, and what it does in one sentence.
Catch: the one condition it needs in order to work, or its main weakness, in the same example.

This is what good notes look like, for "How a pressure cooker works":
Example: You want to cook dry beans for dinner, and it is already six o'clock.
Problem: In a normal pot the beans need two hours, because boiling water never gets hotter than 100 degrees.
Step 1: You lock the lid, so the steam from the boiling water cannot get out.
Step 2: The trapped steam presses down on the water, and now the water can get hotter, up to 120 degrees.
Step 3: The hotter water cooks the beans much faster, so they are soft in thirty minutes.
Name: This is a pressure cooker: a pot that traps steam to make water hotter than normal.
Catch: It needs some water inside, because without water there is no steam and the beans burn.

The example already meets the condition in Catch. Write only the notes about "{topic}"."""

# Only for topics about lists: given for every topic, it made recursion a search through a list, one by one (D71).
LIST_TOPIC = re.compile(r"search|sort", re.IGNORECASE)
LIST_RULE = """
The example has a short list of numbers, written out in full, with the number you want in it, and the steps say which
numbers are looked at."""


class Explainer:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def explain(self, topic: str, sheet: FactSheet) -> str:
        list_rule = LIST_RULE if LIST_TOPIC.search(topic) else ""
        request = REQUEST.format(topic=topic, facts=sheet.numbered(), list_rule=list_rule)
        for _ in range(ATTEMPTS):
            answer = (invoke_with_retry(self.llm, [HumanMessage(content=request)]).content or "").strip()
            if _is_complete(answer) and _finds_what_it_looks_for(answer):
                log.info(f"Explanation:\n{answer}")
                return answer
            log.info(f"  not used (not the seven short notes, or a number that is not in the list):\n{answer}")
        raise RuntimeError("The model did not return a usable explanation. Try again or use a stronger model.")


def _is_complete(answer: str) -> bool:
    """Whether the answer is every note once, in order, each short, and nothing else."""
    rows = [row.strip() for row in answer.splitlines() if row.strip()]
    labels = [row.partition(":")[0] for row in rows]
    return labels == NOTES and all(len(re.findall(r"\S+", row)) <= LONGEST_NOTE for row in rows)


def _finds_what_it_looks_for(answer: str) -> bool:
    """Whether the numbers that the Example talks about are in its list, if it has one ("find 50 in [40, 50, 60]")."""
    example = answer.splitlines()[0]
    listed = re.search(r"\[(.*?)\]", example)
    if not listed:
        return True
    wanted = re.findall(r"\d+", example.replace(listed.group(0), ""))
    return set(wanted) <= set(re.findall(r"\d+", listed.group(1)))
