"""
The Conversation writer: the explanation as people would say it aloud, still without any character.

Two speakers have a conversation (the first is curious, the second knows); one speaker talks to the viewer.
The model writes plain "A:" and "B:" lines, which even a small model gets right. DRAFTS are written and the one
closest to the wanted length and turn-taking is kept.
"""

import logging
import re
from typing import List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from core.script_model import DialogueLine, DialogueScript
from core.script_parser import clean_spoken
from core.script_review import ScriptRequirements
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

DRAFTS = 5
SPEAKER_LABELS = "AB"       # A is the first of the cast
ROOM_FOR_TONE = 0.9         # the plain lines use this share of the word budget; the characters' tone adds words
WORDS_PER_LINE = 11
LONGEST_LINE = 12
_LINE = re.compile(r"^\W*([AB])\W*:\W*(.+)$")

DIALOGUE = """\
Turn these notes about "{topic}" into a conversation between two friends, A and B.

{explanation}

A is the "you" in the notes and has never heard of {topic}. B understands it and helps. Write exactly {lines}
short lines, A and B taking turns, in this order:
1. A tells B what they want to do in the example, with its names and numbers. Then the problem comes up.
2. B explains step 1, step 2 and step 3, one at a time. Between them A asks the question that the next step answers, or
says what that step means for the example.
3. B says what this is called.
4. A asks when it would not work, and B answers with the catch.
5. A says the whole idea back correctly in one sentence.

- Every line answers or follows from the line just before it. Someone who hears only these lines understands everything.
- Say what "it" is: use the name of the thing whenever it could be unclear.
- Use only what the notes say, with the same names and numbers.
- Everyday words. Every line is one whole sentence of 6 to {longest} words. No jokes. Never say "step".

This is what a good conversation looks like, for "How a pressure cooker works":
A: I want beans for dinner, but they need two hours in a pot.
B: That's because boiling water never gets hotter than 100 degrees.
A: So how do I get the water hotter than that?
B: You lock the lid, so the steam from the water can't get out.
A: And what does the trapped steam do to my beans?
B: It presses on the water, and that lets the water reach 120 degrees.
A: So hotter water means the beans cook a lot faster?
B: Yes, they're soft in thirty minutes, and that pot is called a pressure cooker.
A: Is there any way I could still ruin my beans?
B: Yes, if you forget the water, there's no steam and the beans burn.
A: So a pressure cooker traps steam, and that makes the water hotter and faster.

Write only the lines about "{topic}", each starting with "A:" or "B:"."""

MONOLOGUE = """\
Turn these notes about "{topic}" into what one person says to a friend, out loud.

{explanation}

Write exactly {lines} short lines, in this order:
1. The example, as something the listener does ("Say you want to..."), with its names and numbers.
2. The problem.
3. Step 1, step 2 and step 3, one at a time, and what each one does to the example.
4. What this is called.
5. The catch.
6. The whole idea in one sentence.

- Every line follows from the line just before it. Someone who hears only these lines understands everything.
- Say what "it" is: use the name of the thing whenever it could be unclear.
- Use only what the notes say, with the same names and numbers.
- Everyday words. Every line is one whole sentence of 6 to {longest} words. No jokes. Never say "step".

This is what a good one looks like, for "How a pressure cooker works":
A: Say you want beans for dinner, and it's already six o'clock.
A: In a normal pot, dry beans need about two hours.
A: That's because boiling water never gets hotter than 100 degrees.
A: So you use a pot with a lid that locks the steam in.
A: The trapped steam presses on the water, and the water reaches 120 degrees.
A: In that hotter water, your beans are soft in thirty minutes.
A: That pot is called a pressure cooker.
A: But never forget the water, because without steam the beans just burn.
A: So a pressure cooker traps steam to make water hotter, and food cooks faster.

Write only the lines about "{topic}", each starting with "A:"."""


class ConversationWriter:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def write(self, topic: str, cast: List[str], explanation: str, req: ScriptRequirements) -> DialogueScript:
        """The best of DRAFTS plain conversations, or monologues for a cast of one."""
        words = round(req.max_words * ROOM_FOR_TONE)
        lines = _wanted_lines(cast, words)
        template = MONOLOGUE if len(cast) == 1 else DIALOGUE
        request = template.format(topic=topic, explanation=explanation, lines=lines,
                                  longest=LONGEST_LINE)
        drafts = [DialogueScript(topic, cast, lines=self._draft(request, cast)) for _ in range(DRAFTS)]
        misses = [_misses(draft, lines, words) for draft in drafts]
        log.info(f"{DRAFTS} plain drafts, misses {[round(miss, 1) for miss in misses]}; keeping the best")
        best = drafts[misses.index(min(misses))]
        if not best.lines:
            raise RuntimeError("The model did not return a usable conversation. Try again or use a stronger model.")
        return best

    def _draft(self, request: str, cast: List[str]) -> List[DialogueLine]:
        answer = invoke_with_retry(self.llm, [HumanMessage(content=request)]).content or ""
        found = [_LINE.match(row.strip()) for row in answer.splitlines()]
        return [DialogueLine(cast[SPEAKER_LABELS.index(match.group(1)) % len(cast)], "neutral",
                             clean_spoken(match.group(2))) for match in found if match]


def _wanted_lines(cast: List[str], words: int) -> int:
    """As many lines as the words fill; an odd number for two, so that the first speaker also has the last line."""
    lines = words // WORDS_PER_LINE
    return lines if len(cast) == 1 or lines % 2 else lines + 1


def _misses(draft: DialogueScript, lines: int, words: int) -> float:
    """How far a draft is from what was asked: lines too many or too few, every five words over or under, turns not taken."""
    if not draft.lines:
        return float("inf")
    speakers = [line.speaker for line in draft.lines]
    turns_missed = sum(a == b for a, b in zip(speakers, speakers[1:])) if len(draft.cast) > 1 else 0
    wrong_ends = sum(speaker != draft.cast[0] for speaker in (speakers[0], speakers[-1]))
    return abs(len(draft.lines) - lines) + abs(draft.word_count - words) / 5 + turns_missed + wrong_ends
