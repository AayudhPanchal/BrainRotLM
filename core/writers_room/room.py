"""
The writers' room: a script written by a small team of models, as a fixed LangGraph workflow.

    research      Researcher: a web search, distilled into a fact sheet; each fact names its source
    outline       Outliner: the fact sheet as a chain of beats (question -> answer -> what is shown), checked once
    write         Writer: the dialogue from the outline, in character
    check_rules   the hard rules (core/script_review.py): length, pacing, code, who speaks how much
    revise        Writer: the whole script again, with the rule problems as notes, while any remain
    tidy          unwanted code dropped; a long stretch under one card gets a card of its own
    critique      Critic: facts against the fact sheet, does each line follow, in character, funny
    edit          Editor: only the noted lines rewritten; kept unless the Critic then finds more to fix
    finish        an opening card, and no tag text left in the spoken lines

The steps always run in this order, so every run can be compared with the next. The state is saved
after every step, and an interrupted run starts again at the first step whose result is missing.
"""

import copy
import logging
import os
from dataclasses import replace
from typing import Callable, List, Optional

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from core.script_finishing import (ensure_opening_visual, fill_visual_gaps, refuse_leaked_markup,
                                   without_unwanted_code)
from core.script_model import DialogueScript
from core.script_review import MAX_LINES_PER_VISUAL, ScriptRequirements, find_issues
from core.targeted_fixes import TargetedFixer
from core.writer_prompt import system_prompt
from core.writers_room.critic import Critic, Critique
from core.writers_room.outline import Outline, Outliner
from core.writers_room.research import FactSheet, Researcher, Source, search_web
from core.writers_room.writer import Writer, brief

log = logging.getLogger(__name__)

MAX_REVISIONS = 3       # whole-script rewrites for the hard rules
MAX_EDITS = 2           # rounds of line rewrites for the Critic's notes
GAP_FILL_PASSES = 2     # each pass halves every stretch that plays under one card
LINES_PER_BEAT = 2      # a question and its answer
MIN_BEATS = 3


class RoomState(BaseModel):
    """Everything the room has made so far for one script."""
    topic: str
    cast: List[str]
    requirements: ScriptRequirements
    sources: List[Source] = []
    fact_sheet: Optional[FactSheet] = None
    outline: Optional[Outline] = None
    script: Optional[DialogueScript] = None
    rule_issues: List[str] = []
    revisions: int = 0
    revising_stalled: bool = False      # the last revision changed nothing, so another would not either
    critique: Optional[Critique] = None
    edits: int = 0


def beats_for(req: ScriptRequirements) -> int:
    """How many beats fill the script's line budget."""
    middle_lines = (req.min_lines + req.max_lines) / 2
    return max(MIN_BEATS, round(middle_lines / LINES_PER_BEAT))


class WritersRoom:

    def __init__(self, writer_llm: BaseChatModel, reviewer_llm: BaseChatModel,
                 search: Callable[[str], List[Source]] = search_web,
                 max_revisions: int = MAX_REVISIONS, max_edits: int = MAX_EDITS):
        """writer_llm writes and rewrites; reviewer_llm researches, outlines and critiques (e.g. one that thinks)."""
        self.researcher = Researcher(reviewer_llm, search)
        self.outliner = Outliner(reviewer_llm)
        self.writer = Writer(writer_llm)
        self.critic = Critic(reviewer_llm)
        self.editor_llm = writer_llm
        self.max_revisions = max_revisions
        self.max_edits = max_edits
        self.graph = self._build_graph()

    def write(self, topic: str, cast: List[str], req: ScriptRequirements,
              progress_file: Optional[str] = None) -> DialogueScript:
        """The finished script. With `progress_file`, the state is saved there after every step and
        a run that was interrupted continues from it."""
        state = _load(progress_file) or RoomState(topic=topic, cast=cast, requirements=req)
        for values in self.graph.stream(state, stream_mode="values"):
            state = RoomState.model_validate(values)
            if progress_file:
                _save(state, progress_file)
        return state.script

    # --- the workflow ----------------------------------------------------------

    def _build_graph(self):
        graph = StateGraph(RoomState)
        steps = {"research": self.research, "outline": self.outline, "write": self.write_draft,
                 "check_rules": self.check_rules, "revise": self.revise, "tidy": self.tidy,
                 "critique": self.critique, "edit": self.edit, "finish": self.finish}
        for name, step in steps.items():
            graph.add_node(name, step)
        graph.add_conditional_edges(START, self.first_step, ["research", "outline", "write", "check_rules"])
        graph.add_edge("research", "outline")
        graph.add_edge("outline", "write")
        graph.add_edge("write", "check_rules")
        graph.add_conditional_edges("check_rules", self.after_rules, ["revise", "tidy"])
        graph.add_conditional_edges("revise", self.after_rules, ["revise", "tidy"])
        graph.add_edge("tidy", "critique")
        graph.add_conditional_edges("critique", self.after_critique, ["edit", "finish"])
        graph.add_conditional_edges("edit", self.after_critique, ["edit", "finish"])
        graph.add_edge("finish", END)
        return graph.compile()

    @staticmethod
    def first_step(state: RoomState) -> str:
        """The first step whose result the state does not have yet (all of them for a new script)."""
        if state.fact_sheet is None:
            return "research"
        if state.outline is None:
            return "outline"
        if state.script is None:
            return "write"
        return "check_rules"

    def after_rules(self, state: RoomState) -> str:
        """Revise while the rules find problems and a revision can still help."""
        if state.rule_issues and not state.revising_stalled and state.revisions < self.max_revisions:
            return "revise"
        return "tidy"

    def after_critique(self, state: RoomState) -> str:
        """Edit while there is something that must be fixed; improvements alone get one round."""
        if state.edits >= self.max_edits:
            return "finish"
        if state.critique.must_fix:
            return "edit"
        if state.edits == 0 and state.critique.notes:
            return "edit"
        return "finish"

    # --- the steps -------------------------------------------------------------

    def research(self, state: RoomState) -> dict:
        sources, sheet = self.researcher.research(state.topic)
        requirements = replace(state.requirements, allow_code=state.requirements.allow_code and sheet.code_on_screen)
        return {"sources": sources, "fact_sheet": sheet, "requirements": requirements}

    def outline(self, state: RoomState) -> dict:
        outline = self.outliner.outline(state.topic, state.cast, state.fact_sheet, beats_for(state.requirements))
        return {"outline": outline}

    def write_draft(self, state: RoomState) -> dict:
        script = self.writer.draft(self._system_prompt(state), self._brief(state), state.topic, state.cast)
        return {"script": script}

    def check_rules(self, state: RoomState) -> dict:
        issues = find_issues(state.script, state.requirements)
        _report("Draft" if state.revisions == 0 else "Resumed", state.script, issues)
        return {"rule_issues": issues}

    def revise(self, state: RoomState) -> dict:
        """One whole-script revision, kept if it has no more rule problems than the script before."""
        number = state.revisions + 1
        revised = self.writer.revise(self._system_prompt(state), self._brief(state), state.script, state.rule_issues)
        if revised is None or (revised.lines == state.script.lines and revised.visuals == state.script.visuals):
            log.info(f"Revision {number} changed nothing; stopping here")
            return {"revisions": number, "revising_stalled": True}
        issues = find_issues(revised, state.requirements)
        _report(f"Revision {number}", revised, issues)
        if len(issues) > len(state.rule_issues):
            log.info(f"Revision {number} is worse; kept the previous version")
            return {"revisions": number}
        return {"revisions": number, "script": revised, "rule_issues": issues}

    def tidy(self, state: RoomState) -> dict:
        script = without_unwanted_code(state.script, state.requirements)
        for _ in range(GAP_FILL_PASSES):
            if not script.visual_gaps(MAX_LINES_PER_VISUAL):
                break
            script = fill_visual_gaps(self.editor_llm, script, self._system_prompt(state))
        return {"script": script}

    def critique(self, state: RoomState) -> dict:
        return {"critique": self.critic.review(state.script, state.fact_sheet)}

    def edit(self, state: RoomState) -> dict:
        """Rewrite only the noted lines. The edit is kept if it breaks no rule and the Critic then finds
        no more that must be fixed than before; otherwise the script stays as it was."""
        number = state.edits + 1
        flags = [note.as_flag() for note in state.critique.notes]
        log.info(f"Edit {number}: rewriting {len(flags)} noted line(s)")
        edited = TargetedFixer(self.editor_llm, self._system_prompt(state)).fix(state.script, flags)
        if len(find_issues(edited, state.requirements)) > len(find_issues(state.script, state.requirements)):
            log.warning(f"Edit {number} would break the rules; kept the previous version")
            return {"edits": number}
        critique = self.critic.review(edited, state.fact_sheet)
        if len(critique.must_fix) > len(state.critique.must_fix):
            log.warning(f"Edit {number} left more to fix ({len(critique.must_fix)} against "
                        f"{len(state.critique.must_fix)}); kept the previous version")
            return {"edits": number}
        return {"edits": number, "script": edited, "critique": critique}

    def finish(self, state: RoomState) -> dict:
        script = copy.deepcopy(state.script)
        ensure_opening_visual(script)
        refuse_leaked_markup(script)
        for note in state.critique.must_fix:
            log.warning(f"Unresolved, review before publishing: {note.as_flag()}")
        return {"script": script}

    # --- helpers ---------------------------------------------------------------

    @staticmethod
    def _system_prompt(state: RoomState) -> str:
        return system_prompt(state.cast, state.requirements)

    @staticmethod
    def _brief(state: RoomState) -> str:
        return brief(state.topic, state.cast, state.outline)


def _report(stage: str, script: DialogueScript, issues: List[str]) -> None:
    """One row per stage, in the form scripts/evaluate.py reads."""
    log.info(f"{stage}: {len(script.lines)} lines, {script.word_count} words, "
             f"{len(script.visuals)} visuals, {len(issues)} issue(s)")
    for issue in issues:
        log.info(f"  - {issue}")


def _save(state: RoomState, path: str) -> None:
    """Written to one side first, so an interruption never leaves half a file behind."""
    unfinished = path + ".tmp"
    with open(unfinished, "w", encoding="utf-8") as f:
        f.write(state.model_dump_json(indent=2))
    os.replace(unfinished, path)


def _load(path: Optional[str]) -> Optional[RoomState]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            state = RoomState.model_validate_json(f.read())
    except ValueError as e:
        log.warning(f"Ignoring unreadable progress file {path}: {e}")
        return None
    log.info(f"Continuing an interrupted script from {path}")
    return state
