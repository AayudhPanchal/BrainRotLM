"""The writers' room: the steps run in order, edits are kept only when they help, and a run resumes."""

import json
import os
import tempfile
import unittest
from unittest import mock

from core.reel_job import ReelJob
from core.script_review import ScriptRequirements
from core.writers_room import RoomState, WritersRoom
from core.writers_room.critic import Critique, Note
from core.writers_room.outline import Beat, Outline, OutlineReview, BeatNote, Outliner
from core.writers_room.research import NO_RESULTS, Fact, FactSheet, Source, _numbered_sources, pages, search_web
from core.writers_room.room import beats_for
from tests.fake_llm import ScriptedLLM
from tests.test_script import CAST, make_script

SHEET = FactSheet(code_on_screen=False, facts=[Fact(claim="A hash function turns a key into a bucket number.",
                                                     source=1)])
OUTLINE = Outline(beats=[Beat(question="Is a hash map a map?", answer="It files keys into numbered buckets.",
                              facts=[1], show="keys dropping into buckets")])
SOURCES = [Source(title="Hash tables", url="https://example.org/hash", extract="A hash table maps keys to buckets.")]
DRAFT = make_script()
FIXED_LINE = " ".join(["bucket"] * 15) + "."


def wrong_fact(line: int) -> Note:
    return Note(place="LINE", number=line, kind="wrong_fact", problem="wrong", fix="right")


def flat(line: int) -> Note:
    return Note(place="LINE", number=line, kind="flat", problem="generic", fix="a joke")


def room(writer: ScriptedLLM, reviewer: ScriptedLLM, **budget) -> WritersRoom:
    return WritersRoom(writer, reviewer, search=lambda topic: SOURCES, max_revisions=0, **budget)


class FullRunTests(unittest.TestCase):

    def test_research_outline_draft_critique_and_edit_run_in_order(self):
        writer = ScriptedLLM(DRAFT.to_markup(), FIXED_LINE)
        reviewer = ScriptedLLM(SHEET, OUTLINE, OutlineReview(), Critique(notes=[wrong_fact(2)]), Critique())
        with tempfile.TemporaryDirectory() as folder:
            progress = os.path.join(folder, "room.json")
            script = room(writer, reviewer).write("Hash maps", CAST, ScriptRequirements(), progress_file=progress)
            with open(progress, encoding="utf-8") as f:
                saved = json.load(f)
        self.assertEqual(script.lines[1].text, FIXED_LINE)
        self.assertEqual((writer.calls, reviewer.calls), (2, 5))
        self.assertEqual(saved["edits"], 1)
        self.assertEqual(saved["sources"][0]["url"], "https://example.org/hash")

    def test_the_fact_sheet_decides_whether_code_is_shown(self):
        writer = ScriptedLLM(DRAFT.to_markup())
        reviewer = ScriptedLLM(SHEET, OUTLINE, OutlineReview(), Critique())
        with tempfile.TemporaryDirectory() as folder:
            progress = os.path.join(folder, "room.json")
            room(writer, reviewer).write("Hash maps", CAST, ScriptRequirements(), progress_file=progress)
            with open(progress, encoding="utf-8") as f:
                state = RoomState.model_validate_json(f.read())
        self.assertFalse(state.requirements.allow_code)


class EditTests(unittest.TestCase):

    def test_an_edit_that_leaves_more_to_fix_is_thrown_away(self):
        worse = Critique(notes=[wrong_fact(2), wrong_fact(4)])
        writer = ScriptedLLM(DRAFT.to_markup(), FIXED_LINE)
        reviewer = ScriptedLLM(SHEET, OUTLINE, OutlineReview(), Critique(notes=[wrong_fact(2)]), worse)
        script = room(writer, reviewer).write("Hash maps", CAST, ScriptRequirements())
        self.assertEqual(script.lines[1].text, DRAFT.lines[1].text)

    def test_edits_stop_when_the_budget_is_spent(self):
        writer = ScriptedLLM(DRAFT.to_markup(), FIXED_LINE)
        still_wrong = Critique(notes=[wrong_fact(2)])
        reviewer = ScriptedLLM(SHEET, OUTLINE, OutlineReview(), still_wrong)
        room(writer, reviewer, max_edits=2).write("Hash maps", CAST, ScriptRequirements())
        self.assertEqual(writer.calls, 1 + 2)     # the draft, then one line fix per edit

    def test_improvements_alone_get_one_round(self):
        writer = ScriptedLLM(DRAFT.to_markup(), FIXED_LINE)
        reviewer = ScriptedLLM(SHEET, OUTLINE, OutlineReview(), Critique(notes=[flat(2)]), Critique(notes=[flat(4)]))
        script = room(writer, reviewer).write("Hash maps", CAST, ScriptRequirements())
        self.assertEqual(script.lines[1].text, FIXED_LINE)
        self.assertEqual(writer.calls, 2)


class ResumeTests(unittest.TestCase):

    def test_an_interrupted_run_starts_at_the_first_missing_step(self):
        searches = []
        saved = RoomState(topic="Hash maps", cast=CAST, requirements=ScriptRequirements(),
                          fact_sheet=SHEET, outline=OUTLINE, script=DRAFT)
        reviewer = ScriptedLLM(Critique())
        with tempfile.TemporaryDirectory() as folder:
            progress = os.path.join(folder, "room.json")
            with open(progress, "w", encoding="utf-8") as f:
                f.write(saved.model_dump_json())
            WritersRoom(ScriptedLLM(), reviewer, search=searches.append, max_revisions=0).write(
                "Hash maps", CAST, ScriptRequirements(), progress_file=progress)
        self.assertEqual((searches, reviewer.calls), ([], 1))

    def test_starting_over_forgets_the_rooms_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            job = ReelJob(folder, "hash_maps", {"topic": "Hash maps"})
            with open(job.room_progress, "w", encoding="utf-8") as f:
                f.write("{}")
            job.start_over()
            self.assertFalse(os.path.exists(job.room_progress))


class PlanningTests(unittest.TestCase):

    def test_an_outline_with_problems_is_planned_again(self):
        better = Outline(beats=OUTLINE.beats * 2)
        reviewer = ScriptedLLM(OUTLINE, OutlineReview(notes=[BeatNote(beat=1, problem="unsupported", fix="use fact 1")]),
                               better)
        self.assertEqual(Outliner(reviewer).outline("Hash maps", CAST, SHEET, beats=2), better)

    def test_two_lines_per_beat(self):
        self.assertEqual(beats_for(ScriptRequirements(min_lines=12, max_lines=18)), 8)

    def test_only_results_with_a_page_address_can_be_sources(self):
        hits = [{"href": "/go/v1/AYBj", "title": "redirect", "body": "x"},
                {"href": "https://example.org/dns", "title": "DNS", "body": "y"},
                {"href": "https://example.org/dns", "title": "DNS again", "body": "y"}]
        self.assertEqual([source.url for source in pages(hits)], ["https://example.org/dns"])

    def test_without_search_results_the_model_is_told_to_use_its_own_knowledge(self):
        with mock.patch("ddgs.DDGS", side_effect=OSError("offline")):
            self.assertEqual(search_web("Hash maps"), [])
        self.assertEqual(_numbered_sources([]), NO_RESULTS)


if __name__ == "__main__":
    unittest.main()
