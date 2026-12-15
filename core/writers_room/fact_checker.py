"""
The small room's fact checker: one look at the finished script against its fact sheet.

It judges facts and nothing else. The five-role room's Critic judged facts, flow, character and humour in one
call, and passed 10 of 12 scripts without a note (ablation A1).
"""

import logging
from typing import List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from core.fact_check import FactCheckVerdict, FactFinding, real_problems
from core.script_model import DialogueScript, numbered_for_review
from core.writers_room.research import FactSheet
from providers.llm.factory import structured
from providers.llm.retry import invoke_with_retry

log = logging.getLogger(__name__)

SYSTEM = """\
You check the facts of a short comedy explainer before it is published. Beginners will believe what it
says, so a wrong fact said with confidence is the worst thing it can contain.

The comedy runs on wrong guesses that the next line corrects. They are deliberate: never report one, and
never report a line marked ASKER. Check the corrections and the on-screen text.

Report a spoken line or on-screen text only if it:
- contradicts the fact sheet, or
- is wrong, or would leave the viewer believing something false, even if the sheet does not cover it.
Jokes, exaggeration and character voice are not errors. A true claim the sheet does not cover is fine."""

REQUEST = """\
Topic: {topic}

Fact sheet:
{facts}

Script (spoken lines, then on-screen text):
{script}

Go through every line and every card, and compare each number and each claim with the sheet. For each error
give LINE or VISUAL, its number, what is wrong, and the correct version. Report nothing that is correct."""


class SheetFactChecker:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def review(self, script: DialogueScript, sheet: FactSheet) -> List[str]:
        """The script's factual errors as editor's notes; none, with a warning, if the model is unavailable."""
        messages = [SystemMessage(content=SYSTEM),
                    HumanMessage(content=REQUEST.format(topic=script.topic, facts=sheet.numbered(),
                                                        script=numbered_for_review(script)))]
        try:
            verdict = invoke_with_retry(structured(self.llm, FactCheckVerdict), messages)
        except Exception as e:
            log.warning(f"The fact checker is unavailable ({e}); this script goes out unchecked")
            return []
        verdict.findings = [finding for finding in verdict.findings if not _is_the_askers_line(finding, script)]
        errors = real_problems(verdict)
        log.info(f"Facts: {len(errors)} error(s)")
        for error in errors:
            log.info(f"  - {error}")
        return errors


def _is_the_askers_line(finding: FactFinding, script: DialogueScript) -> bool:
    """The asker's guesses are wrong on purpose, and the model reported them even when told not to."""
    if len(script.cast) == 1 or finding.place != "LINE" or not 1 <= finding.number <= len(script.lines):
        return False
    return script.lines[finding.number - 1].speaker == script.cast[0]
