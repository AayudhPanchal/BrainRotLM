"""
The writers' room: from a topic to a finished script, one small job per step, as a fixed LangGraph workflow.

    research   Researcher: a web search, distilled into a fact sheet; each fact names its source
    explain    Explainer: the topic as seven short notes that follow one small example
    converse   ConversationWriter: the explanation as a conversation, or as a monologue for a cast of one
    tone       ToneCoach: every line the way its character says it, meaning unchanged
    cards      CardMaker: the title and the on-screen cards, from the plain lines
    finish     the script's last checks

What is taught is settled before anyone is in character: a small model that has to get the facts, the logic and the
character right in one go gets none of them right (D70). The state is saved after every step, and an interrupted run
starts again at the first step whose result is missing.
"""

import logging
from typing import Callable, List, Optional

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from core.script_finishing import ensure_opening_visual, refuse_leaked_markup
from core.script_model import DialogueScript
from core.script_review import ScriptRequirements, find_issues
from core.writers_room.cards import CardMaker
from core.writers_room.converse import ConversationWriter
from core.writers_room.explain import Explainer
from core.writers_room.progress import load_progress, report_stage, save_progress
from core.writers_room.research import FactSheet, Researcher, Source, search_web
from core.writers_room.tone import ToneCoach

log = logging.getLogger(__name__)


class RoomState(BaseModel):
    """Everything the room has made so far for one script."""
    topic: str
    cast: List[str]
    requirements: ScriptRequirements
    sources: List[Source] = []
    fact_sheet: Optional[FactSheet] = None
    explanation: Optional[str] = None
    conversation: Optional[DialogueScript] = None   # plain: nobody is in character yet
    in_character: Optional[DialogueScript] = None
    script: Optional[DialogueScript] = None         # in character, with its title and cards


class WritersRoom:

    def __init__(self, writer_llm: BaseChatModel, reviewer_llm: BaseChatModel,
                 search: Callable[[str], List[Source]] = search_web):
        """writer_llm writes; reviewer_llm distils the facts from the search results."""
        self.researcher = Researcher(reviewer_llm, search)
        self.explainer = Explainer(writer_llm)
        self.conversation_writer = ConversationWriter(writer_llm)
        self.tone_coach = ToneCoach(writer_llm)
        self.card_maker = CardMaker(writer_llm)
        # Each step with the part of the state it makes, in the order they run.
        self.steps = [("research", self.research, "fact_sheet"), ("explain", self.explain, "explanation"),
                      ("converse", self.converse, "conversation"), ("tone", self.tone, "in_character"), ("cards", self.cards, "script")]
        self.graph = self._build_graph()

    def write(self, topic: str, cast: List[str], req: ScriptRequirements,
              progress_file: Optional[str] = None) -> DialogueScript:
        """The finished script. With `progress_file`, the state is saved there after every step and
        a run that was interrupted continues from it."""
        state = load_progress(RoomState, progress_file) or RoomState(topic=topic, cast=cast, requirements=req)
        for values in self.graph.stream(state, stream_mode="values"):
            state = RoomState.model_validate(values)
            if progress_file:
                save_progress(state, progress_file)
        return state.script

    # --- the workflow ----------------------------------------------------------

    def _build_graph(self):
        graph = StateGraph(RoomState)
        for name, step, _ in self.steps:
            graph.add_node(name, step)
        graph.add_node("finish", self.finish)
        names = [name for name, _, _ in self.steps] + ["finish"]
        graph.add_conditional_edges(START, self.first_step, names)
        for name, following in zip(names, names[1:]):
            graph.add_edge(name, following)
        graph.add_edge("finish", END)
        return graph.compile()

    def first_step(self, state: RoomState) -> str:
        """The first step whose result the state does not have yet (research for a new script)."""
        return next((name for name, _, result in self.steps if getattr(state, result) is None), "finish")

    # --- the steps -------------------------------------------------------------

    def research(self, state: RoomState) -> dict:
        sources, sheet = self.researcher.research(state.topic)
        return {"sources": sources, "fact_sheet": sheet}

    def explain(self, state: RoomState) -> dict:
        return {"explanation": self.explainer.explain(state.topic, state.fact_sheet)}

    def converse(self, state: RoomState) -> dict:
        return {"conversation": self.conversation_writer.write(state.topic, state.cast, state.explanation,
                                                               state.requirements)}

    def tone(self, state: RoomState) -> dict:
        return {"in_character": self.tone_coach.rewrite(state.conversation)}

    def cards(self, state: RoomState) -> dict:
        title = self.card_maker.title(state.conversation)
        cards = self.card_maker.cards(state.conversation, state.requirements)
        return {"script": DialogueScript(state.topic, state.cast, title, state.in_character.lines, cards)}

    def finish(self, state: RoomState) -> dict:
        ensure_opening_visual(state.script)
        refuse_leaked_markup(state.script)
        report_stage("Draft", state.script, find_issues(state.script, state.requirements))
        return {"script": state.script}
