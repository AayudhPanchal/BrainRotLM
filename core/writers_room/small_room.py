"""
The small room: a script from three roles instead of five.

    plan          Planner: facts from a web search, the asker's one misunderstanding, the beats built on it
    draft         Writer: the dialogue from the plan
    revise        Writer: the whole script once more, if the hard rules (core/script_review.py) find problems
    tidy          unwanted code dropped; a long stretch under one card gets a card of its own
    check_facts   Fact checker: the wrong lines and cards, each rewritten with its neighbours in view
    finish        an opening card, and no tag text left in the spoken lines

It leaves out what earned nothing in ablation A1: the outline check, the second and third revision, and a Critic
that also judges humour. The steps always run in this order; the state is saved after each, so an interrupted
run continues at the step it was on.
"""

import logging
from dataclasses import replace
from typing import Callable, List, Optional

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from config.characters import CHARACTERS
from core.script_finishing import ensure_opening_visual, refuse_leaked_markup, tidy_cards
from core.script_model import DialogueScript
from core.script_review import ScriptRequirements, find_issues
from core.targeted_fixes import TargetedFixer
from core.writer_prompt import system_prompt
from core.writers_room.fact_checker import SheetFactChecker
from core.writers_room.planner import Planner, ReelPlan, shape_for
from core.writers_room.progress import load_progress, report_stage, save_progress
from core.writers_room.research import Source, search_web
from core.writers_room.writer import Writer

log = logging.getLogger(__name__)

BRIEF = """\
Topic: {topic}

THE RUNNING JOKE: {misunderstanding}
THE ENDING: {payoff}

Write the script from this plan, beat by beat and in this order, then the ending.

{beats}

- {asking}. It stays a wrong guess from inside the running joke: never turn it
  into a plain question. {explainer} says each CORRECTION in character, answering exactly what was just
  said. The plan gives the fact; you give it the attitude.
- Every joke grows out of the running joke. No unrelated ones, and no catchphrases from the show.
- Never add a fact the plan does not have.
- Start a new VISUAL at each beat, showing what the plan says, and one at the ending.
- Keep it short: a GUESS has at most {question_words} words, a CORRECTION at most {answer_words}, and the
  whole script at most {max_words}."""


class SmallRoomState(BaseModel):
    """Everything the small room has made so far for one script."""
    topic: str
    cast: List[str]
    requirements: ScriptRequirements
    steps_done: int = 0
    sources: List[Source] = []
    plan: Optional[ReelPlan] = None
    script: Optional[DialogueScript] = None


class SmallRoom:

    def __init__(self, writer_llm: BaseChatModel, reviewer_llm: BaseChatModel,
                 search: Callable[[str], List[Source]] = search_web):
        """writer_llm writes and rewrites; reviewer_llm plans and checks facts (e.g. one that thinks)."""
        self.planner = Planner(reviewer_llm, search)
        self.writer = Writer(writer_llm)
        self.fact_checker = SheetFactChecker(reviewer_llm)
        self.editor_llm = writer_llm
        self.steps = [self.plan, self.draft, self.revise, self.tidy, self.check_facts, self.finish]

    def write(self, topic: str, cast: List[str], req: ScriptRequirements,
              progress_file: Optional[str] = None) -> DialogueScript:
        """The finished script. With `progress_file`, the state is saved there after every step and
        a run that was interrupted continues from it."""
        state = (load_progress(SmallRoomState, progress_file)
                 or SmallRoomState(topic=topic, cast=cast, requirements=req))
        for step in self.steps[state.steps_done:]:
            step(state)
            state.steps_done += 1
            if progress_file:
                save_progress(state, progress_file)
        return state.script

    # --- the steps, in order ---------------------------------------------------

    def plan(self, state: SmallRoomState) -> None:
        state.sources, state.plan = self.planner.plan(state.topic, state.cast, state.requirements)
        shows_code = state.requirements.allow_code and state.plan.code_on_screen
        state.requirements = replace(state.requirements, allow_code=shows_code)

    def draft(self, state: SmallRoomState) -> None:
        state.script = self.writer.draft(_system_prompt(state), brief(state), state.topic, state.cast)

    def revise(self, state: SmallRoomState) -> None:
        """One whole-script revision, kept if it has no more rule problems than the draft."""
        issues = find_issues(state.script, state.requirements)
        report_stage("Draft", state.script, issues)
        if not issues:
            return
        revised = self.writer.revise(_system_prompt(state), brief(state), state.script, issues)
        if revised is None:
            log.info("The revision was not usable; kept the draft")
            return
        issues_left = find_issues(revised, state.requirements)
        report_stage("Revision 1", revised, issues_left)
        if len(issues_left) > len(issues):
            log.info("Revision 1 is worse; kept the draft")
            return
        state.script = revised

    def tidy(self, state: SmallRoomState) -> None:
        state.script = tidy_cards(self.editor_llm, state.script, state.requirements, _system_prompt(state))

    def check_facts(self, state: SmallRoomState) -> None:
        errors = self.fact_checker.review(state.script, state.plan)
        if errors:
            state.script = TargetedFixer(self.editor_llm, _system_prompt(state)).fix(state.script, errors)

    def finish(self, state: SmallRoomState) -> None:
        ensure_opening_visual(state.script)
        refuse_leaked_markup(state.script)


def _system_prompt(state: SmallRoomState) -> str:
    return system_prompt(state.cast, state.requirements)


def brief(state: SmallRoomState) -> str:
    """What to write: the running joke, the beats and the ending, with each line's length."""
    asker, explainer = CHARACTERS[state.cast[0]].name, CHARACTERS[state.cast[-1]].name
    asking = f"{asker} says each GUESS in character" if len(state.cast) > 1 else f"{asker} voices each GUESS for the viewer"
    shape = shape_for(state.requirements)
    return BRIEF.format(topic=state.topic, misunderstanding=state.plan.misunderstanding, payoff=state.plan.payoff,
                        beats=state.plan.beats_as_text(), asking=asking, explainer=explainer, question_words=shape.question_words,
                        answer_words=shape.answer_words, max_words=state.requirements.max_words)
