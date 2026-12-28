"""
The Explainer: the fact sheet as a short explanation in plain words, for someone who knows nothing about the topic.

Everything after it only changes the form (a conversation, then the characters' tone), so what the reel
teaches is settled here, while it is still a few short sentences.
"""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from core.writers_room.research import FactSheet
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

# Free text, not JSON: made to fill in fields, a 4B model answers "using a phone app" and "slow loading" (D70).
REQUEST = """\
You explain things to people who know nothing about them. Explain "{topic}".

These facts are true. Use the ones you need and never contradict them:
{facts}

Write these five notes in plain everyday words. Each note is one whole sentence of at most 25 words:
Meaning: what {topic} really is, and the one thing that makes it different from similar ideas.
Situation: a real moment when an ordinary grown-up uses a phone, an app, a website or something at home, and
exactly that meaning is at work.
Problem: what would be slow, broken or impossible in that situation without it. If {topic} is itself a problem, say
what it breaks.
Steps: what happens in that situation, in order, in three steps, each a whole sentence of at most 15 words, with real
things and small numbers. The steps must show the one thing from Meaning.
Limit: the most important thing it needs in order to work, or that can go wrong with it.

If a technical word is needed, say what it means in the same sentence. Never mention the numbers of the facts. Write
only the five notes."""


class Explainer:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def explain(self, topic: str, sheet: FactSheet) -> str:
        request = REQUEST.format(topic=topic, facts=sheet.numbered())
        explanation = (invoke_with_retry(self.llm, [HumanMessage(content=request)]).content or "").strip()
        if not explanation:
            raise RuntimeError("The model did not return an explanation. Try again or use a stronger model.")
        log.info(f"Explanation:\n{explanation}")
        return explanation
