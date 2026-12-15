"""The small room: three roles in a fixed order, one revision, facts fixed with their neighbours in view."""

import os
import tempfile
import unittest
from unittest import mock

from config.settings import settings
from core.dialogue_pipeline import DialogueReelPipeline
from core.script_review import ScriptRequirements
from core.targeted_fixes import TargetedFixer
from core.writers_room import SmallRoom, SmallRoomState, WritersRoom
from core.writers_room.planner import GuessBeat, Planner, ReelPlan, shape_for
from core.writers_room.progress import save_progress
from core.writers_room.research import Fact, Source
from core.writers_room.small_room import brief
from tests.fake_llm import NO_FINDINGS, ScriptedLLM, findings
from tests.test_script import CAST, make_script

SOURCES = [Source(title="Hash tables", url="https://example.org/hash", extract="A hash table maps keys to buckets.")]
PLAN = ReelPlan(
    code_on_screen=False,
    facts=[Fact(claim="A hash function turns a key into a bucket number.", source=1)],
    misunderstanding="A hash map is breakfast.",
    beats=[GuessBeat(wrong_guess="Is it served hot?", correction="It files keys into numbered buckets.",
                     facts=[1], show="keys dropping into buckets")],
    payoff="Rex still wants ketchup.")
DRAFT = make_script()
NO_RULES_BROKEN = ScriptRequirements(min_lines=1, max_lines=30, min_words=1, max_words=900, min_visuals=0)
TOO_LONG = ScriptRequirements(min_lines=1, max_lines=30, min_words=1, max_words=60, min_visuals=0)
FIXED_LINE = " ".join(["bucket"] * 15) + "."


def write(writer: ScriptedLLM, reviewer: ScriptedLLM, req: ScriptRequirements = NO_RULES_BROKEN, **options):
    return SmallRoom(writer, reviewer, search=lambda topic: SOURCES).write("Hash maps", CAST, req, **options)


class StepTests(unittest.TestCase):

    def test_a_sound_draft_takes_three_calls(self):
        with mock.patch("core.writers_room.small_room.find_issues", return_value=[]):
            writer, reviewer = ScriptedLLM(DRAFT.to_markup()), ScriptedLLM(PLAN, NO_FINDINGS)
            script = write(writer, reviewer)
        self.assertEqual((writer.calls, reviewer.calls), (1, 2))
        self.assertEqual([line.text for line in script.lines], [line.text for line in DRAFT.lines])

    def test_a_script_is_revised_only_once(self):
        writer, reviewer = ScriptedLLM(DRAFT.to_markup()), ScriptedLLM(PLAN, NO_FINDINGS)
        write(writer, reviewer, TOO_LONG)
        self.assertEqual(writer.calls, 2)       # the draft and one revision, though it is still too long

    def test_a_worse_revision_is_thrown_away(self):
        worse = make_script(n_lines=4)
        with mock.patch("core.writers_room.small_room.find_issues", side_effect=[["one"], ["one", "two"]]):
            script = write(ScriptedLLM(DRAFT.to_markup(), worse.to_markup()), ScriptedLLM(PLAN, NO_FINDINGS))
        self.assertEqual(len(script.lines), len(DRAFT.lines))

    def test_only_the_line_with_a_wrong_fact_is_rewritten(self):
        with mock.patch("core.writers_room.small_room.find_issues", return_value=[]):
            script = write(ScriptedLLM(DRAFT.to_markup(), FIXED_LINE),
                           ScriptedLLM(PLAN, findings(("LINE", 2, "wrong", "right"))))
        self.assertEqual(script.lines[1].text, FIXED_LINE)
        self.assertEqual(script.lines[3].text, DRAFT.lines[3].text)

    def test_the_askers_wrong_guesses_are_left_alone(self):
        with mock.patch("core.writers_room.small_room.find_issues", return_value=[]):
            writer = ScriptedLLM(DRAFT.to_markup(), FIXED_LINE)
            script = write(writer, ScriptedLLM(PLAN, findings(("LINE", 1, "wrong", "right"))))
        self.assertEqual(script.lines[0].text, DRAFT.lines[0].text)
        self.assertEqual(writer.calls, 1)

    def test_an_interrupted_run_continues_at_the_step_it_was_on(self):
        saved = SmallRoomState(topic="Hash maps", cast=CAST, requirements=NO_RULES_BROKEN, steps_done=4,
                               plan=PLAN, script=DRAFT)
        writer, reviewer = ScriptedLLM(), ScriptedLLM(NO_FINDINGS)
        with tempfile.TemporaryDirectory() as folder:
            progress = os.path.join(folder, "room.json")
            save_progress(saved, progress)
            write(writer, reviewer, progress_file=progress)
        self.assertEqual((writer.calls, reviewer.calls), (0, 1))     # only the fact check was left


class PlanTests(unittest.TestCase):

    def test_the_exchanges_fit_the_word_budget(self):
        req = DialogueReelPipeline().requirements_for(45, ["michael", "dwight"])
        shape = shape_for(req)
        self.assertLessEqual((shape.beats + 1) * (shape.question_words + shape.answer_words), req.max_words)
        self.assertLess(shape.question_words, shape.answer_words)

    def test_fact_numbers_and_think_tags_never_reach_the_spoken_lines(self):
        beat = GuessBeat(wrong_guess="Is it hot?", correction="False. It files keys. (Fact 1)", facts=[1], show="keys")
        self.assertEqual(beat.correction, "False. It files keys.")
        self.assertEqual(ReelPlan(**{**PLAN.model_dump(), "payoff": "So, no eggs? /think"}).payoff, "So, no eggs?")

    def test_a_plan_that_copies_the_example_is_made_again(self):
        copied = PLAN.model_copy(update={"payoff": "Fine. One kilo of Apple, please."})
        reviewer = ScriptedLLM(copied, PLAN)
        _, plan = Planner(reviewer, search=lambda topic: SOURCES).plan("Hash maps", CAST, NO_RULES_BROKEN)
        self.assertEqual((plan, reviewer.calls), (PLAN, 2))

    def test_the_writer_is_given_the_running_joke_and_no_fact_numbers(self):
        text = brief(SmallRoomState(topic="Hash maps", cast=CAST, requirements=NO_RULES_BROKEN, plan=PLAN))
        self.assertIn("A hash map is breakfast.", text)
        self.assertIn("Rex still wants ketchup.", text)
        self.assertNotIn("facts", text.split("BEAT 1")[1].split("SHOW")[0])


class NeighbourTests(unittest.TestCase):

    def test_a_line_is_fixed_with_the_lines_around_it_in_view(self):
        llm = mock.Mock()
        llm.invoke.return_value.content = FIXED_LINE
        script = make_script(n_lines=3)
        script.lines[0].text, script.lines[2].text = "What is a bucket?", "Who carries it?"
        TargetedFixer(llm, "sys").fix(script, ["Fact check — LINE 2: wrong -> right"])
        request = llm.invoke.call_args.args[0][1].content
        self.assertIn("What is a bucket?", request)
        self.assertIn("Who carries it?", request)


class ChoiceTests(unittest.TestCase):

    def test_the_setting_picks_the_room(self):
        for name, room in (("small_room", SmallRoom), ("writers_room", WritersRoom)):
            with mock.patch.object(settings, "SCRIPT_WRITER", name), \
                    mock.patch.object(DialogueReelPipeline, "_writer_and_reviewer",
                                      return_value=(ScriptedLLM(), ScriptedLLM())):
                self.assertIsInstance(DialogueReelPipeline().room, room)


if __name__ == "__main__":
    unittest.main()
