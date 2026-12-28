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
LONGEST_LINE = 14
_LINE = re.compile(r"^\W*([AB])\W*:\W*(.+)$")

DIALOGUE = """\
Turn this explanation of "{topic}" into a conversation.

{explanation}

Write exactly {lines} short lines between A and B that go through the situation, the problem, the steps and the limit, in
that order. A is an ordinary person who has never heard of {topic}. B knows it well and talks like a friend, not
a textbook.
- It opens with A talking about the situation, as if it just happened to them. A does not ask for a definition.
- Every line responds to the line just before it. A reacts, guesses, doubts or asks. A never explains a step
  before B has said it.
- B gives one new piece of information in every line, and stays with the same situation from start to finish.
- When A guesses wrong, B says so and gives the right answer. When A is right, B agrees and adds the next piece.
- Once A has understood the steps, B says that this is called {topic}.
- B explains the limit when A wonders what could go wrong.
- A and B always take turns. In the last line, A says the whole idea back correctly in one sentence.
- Everyday words. If a technical word is needed, B says what it means in the same line.
- Every line is one whole sentence of 8 to {longest} words. No names and no jokes.

Write only the lines, each starting with "A:" or "B:"."""

MONOLOGUE = """\
Turn this explanation of "{topic}" into what one person says to a friend, out loud.

{explanation}

Write exactly {lines} short lines, all said by the same person, A, that go through the situation, the problem, the steps and
the limit, in that order.
- It opens with the situation, as something that happens to the listener ("You know when you..."), not a definition.
- Every line follows from the line just before it. Two or three lines are the question the listener has at that
  moment, and the next line answers it.
- One new piece of information at a time, and the same situation from start to finish.
- After the steps, say that this is called {topic}.
- The last line says the whole idea in one sentence.
- Everyday words. If a technical word is needed, say what it means in the same line.
- Every line is one whole sentence of 8 to {longest} words. No names and no jokes.

Write only the lines, each starting with "A:"."""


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
    """How far a draft is from what was asked: lines too many or too few, tens of words over or under, turns not taken."""
    if not draft.lines:
        return float("inf")
    speakers = [line.speaker for line in draft.lines]
    turns_missed = sum(a == b for a, b in zip(speakers, speakers[1:])) if len(draft.cast) > 1 else 0
    wrong_ends = sum(speaker != draft.cast[0] for speaker in (speakers[0], speakers[-1]))
    return abs(len(draft.lines) - lines) + abs(draft.word_count - words) / 10 + turns_missed + wrong_ends
