"""Script layer: parsing LLM output, the data model, and quality review."""

import os
import tempfile
import unittest

from core.script_model import DialogueLine, DialogueScript, Visual, parse_line_numbers
from core.script_parser import clean_spoken, parse_dialogue
from core.script_review import ScriptRequirements, find_issues

CAST = ["rex", "otto"]

SAMPLE = """<TITLE>Hash Maps Fast</TITLE>
<DIALOGUE>
<VISUAL type="image" caption="Keys to buckets">hash map bucket diagram</VISUAL>
<LINE speaker="Rex Scott" emotion="confused">So a hash map is a filing cabinet?</LINE>
<LINE speaker="otto" emotion="annoyed">No. It's O(1) lookup using a hash function.</LINE>
<VISUAL type="code" lang="python">
```python
def get(table, key):
    idx = hash(key) % len(table)
    return table[idx]
```
</VISUAL>
<LINE speaker="otto" emotion="made-up">First hash the key [laughs] then index.</LINE>
<VISUAL type="highlight" lines="2"/>
<LINE speaker="rex" emotion="shocked">Wait, that's it?!</LINE>
<VISUAL type="keypoint">O(1) average
Resize when load > 0.75</VISUAL>
<LINE speaker="otto" emotion="proud">That's it.</LINE>
</DIALOGUE>"""


def make_script(n_lines=12, visuals_every=2, code=None):
    """Asker (rex) asks short questions; the explainer (otto) answers at length."""
    def text(i):
        return " ".join(["word"] * 6) + "?" if i % 2 == 0 else " ".join(["word"] * 16) + "."
    lines = [DialogueLine(CAST[i % 2], ["neutral", "excited", "confused"][i % 3], text(i))
             for i in range(n_lines)]
    visuals = [Visual("image", "hash map bucket diagram", i, caption=f"Label {i}")
               for i in range(0, n_lines, visuals_every)]
    if code:
        visuals[1] = Visual("code", code, visuals[1].line_index)
    return DialogueScript("Hash maps", CAST, "Title", lines, visuals)


class ParserTests(unittest.TestCase):

    def setUp(self):
        self.script = parse_dialogue(SAMPLE, "Hash maps", CAST)

    def test_title_lines_and_speakers(self):
        self.assertEqual(self.script.title, "Hash Maps Fast")
        self.assertEqual([l.speaker for l in self.script.lines], ["rex", "otto", "otto", "rex", "otto"])

    def test_unknown_emotion_falls_back_to_neutral(self):
        self.assertEqual(self.script.lines[2].emotion, "neutral")

    def test_visuals_attach_to_the_following_line(self):
        self.assertEqual([(v.kind, v.line_index) for v in self.script.visuals],
                         [("image", 0), ("code", 2), ("highlight", 3), ("keypoint", 4)])

    def test_code_fences_are_stripped_and_dedented(self):
        code = self.script.visuals[1].content
        self.assertTrue(code.startswith("def get(table, key):"))
        self.assertNotIn("```", code)

    def test_keypoint_keeps_symbols(self):
        self.assertIn("O(1)", self.script.visuals[3].content)
        self.assertIn(">", self.script.visuals[3].content)

    def test_missing_closing_tag_does_not_swallow_following_tags(self):
        # What llama3.2 produced: a LINE without </LINE>, followed by a VISUAL and more LINEs.
        raw = ('<LINE speaker="rex" emotion="curious">How does the internet find a website?</LINE>\n'
               '<LINE speaker="otto" emotion="neutral">DNS turns names into IP addresses.\n'
               '<VISUAL type="image" caption="DNS lookup">DNS resolution flowchart</VISUAL>\n'
               '<LINE speaker="rex" emotion="confused">So what is the point?</LINE>\n'
               '<LINE speaker="otto" emotion="annoyed">Caching. Obviously.')
        script = parse_dialogue(raw, "DNS", CAST)
        self.assertEqual([l.speaker for l in script.lines], ["rex", "otto", "rex", "otto"])
        self.assertEqual(script.lines[1].text, "DNS turns names into IP addresses.")
        self.assertEqual(script.lines[3].text, "Caching. Obviously.")
        self.assertEqual([(v.kind, v.line_index) for v in script.visuals], [("image", 2)])

    def test_repeated_line_is_a_review_issue(self):
        # Lines 6 and 13 of the qwen2.5-coder DNS script were the same sentence.
        from core.script_review import _repetition_issues
        lines = [DialogueLine("otto", "neutral", "Resolvers cache responses to reduce queries."),
                 DialogueLine("rex", "confused", "So it goes through all those steps every time?"),
                 DialogueLine("otto", "neutral", "Not always. Resolvers cache results."),
                 DialogueLine("otto", "neutral", "Resolvers cache responses to reduce queries.")]
        script = DialogueScript("DNS", CAST, "DNS", lines, [])
        self.assertEqual(_repetition_issues(script),
                         ["Lines [4] repeat an earlier line; replace each with a new step, example or detail."])

    def test_leaked_markup_is_a_review_issue(self):
        from core.script_review import has_leaked_markup
        self.assertTrue(has_leaked_markup('Caching. VISUAL type="layers" caption="DNS Cache Levels"DNS cache'))
        self.assertTrue(has_leaked_markup('it. LINE speaker="rex" emotion="confused" Okay'))
        self.assertFalse(has_leaked_markup("Pick the right type of cache line for the visual."))

    def test_plain_text_fallback(self):
        script = parse_dialogue("Rex: What is a stack?\nOtto (proud): Last in, first out.", "Stacks", CAST)
        self.assertEqual([(l.speaker, l.emotion) for l in script.lines], [("rex", "neutral"), ("otto", "proud")])


class MonologueTests(unittest.TestCase):

    def test_single_narrator_prompt_and_parsing(self):
        from core.writer_prompt import system_prompt
        prompt = system_prompt(["otto"], ScriptRequirements())
        self.assertIn("NARRATOR", prompt)
        self.assertNotIn("ASKER", prompt)
        script = parse_dialogue('<LINE speaker="??" emotion="proud">Bears eat beets.</LINE>'
                                '<LINE speaker="otto">Identity theft is not a joke.</LINE>', "Bears", ["otto"])
        self.assertEqual([l.speaker for l in script.lines], ["otto", "otto"])

    def test_role_checks_skip_monologues(self):
        script = make_script()
        for line in script.lines:
            line.speaker = "otto"
        script.cast = ["otto"]
        self.assertFalse(any("asker" in i for i in find_issues(script, ReviewTests.REQ)))

    def test_cli_accepts_one_character(self):
        from main import parse_cast
        self.assertEqual(parse_cast("Otto"), ["otto"])


class FlowVisualTests(unittest.TestCase):

    def test_flow_steps_parse_from_arrows_or_lines_and_round_trip(self):
        raw = ('<VISUAL type="flow" caption="DNS lookup">1. Browser asks resolver -> Resolver asks root\n'
               'Root names the TLD</VISUAL><LINE speaker="otto">x</LINE>')
        script = parse_dialogue(raw, "DNS", CAST)
        v = script.visuals[0]
        self.assertEqual(v.kind, "flow")
        self.assertEqual(v.content.splitlines(), ["Browser asks resolver", "Resolver asks root", "Root names the TLD"])
        self.assertEqual(parse_dialogue(script.to_markup(), "DNS", CAST).visuals, script.visuals)

    def test_invented_step_tags_become_separators(self):
        raw = ('<VISUAL type="flow"><STEP>Browser cache</STEP><STEP>OS cache</STEP><STEP>Resolver</STEP></VISUAL>'
               '<LINE speaker="otto">x</LINE>')
        self.assertEqual(parse_dialogue(raw, "t", CAST).visuals[0].content.splitlines(),
                         ["Browser cache", "OS cache", "Resolver"])

    def test_layers_visual_parses_and_round_trips(self):
        raw = ('<VISUAL type="layers" caption="Memory hierarchy">L1 cache: ~1 ns\nRAM: ~100 ns\nSSD: ~100 us</VISUAL>'
               '<LINE speaker="otto">x</LINE>')
        script = parse_dialogue(raw, "Memory", CAST)
        v = script.visuals[0]
        self.assertEqual((v.kind, v.caption), ("layers", "Memory hierarchy"))
        self.assertEqual(v.content.splitlines(), ["L1 cache: ~1 ns", "RAM: ~100 ns", "SSD: ~100 us"])
        self.assertEqual(parse_dialogue(script.to_markup(), "Memory", CAST).visuals, script.visuals)

    def test_seven_layer_stack_keeps_every_layer(self):
        layers = ["Application", "Presentation", "Session", "Transport", "Network", "Data Link", "Physical"]
        raw = '<VISUAL type="layers">' + " -> ".join(layers) + '</VISUAL><LINE speaker="otto">x</LINE>'
        self.assertEqual(parse_dialogue(raw, "OSI", CAST).visuals[0].content.splitlines(), layers)

    def test_too_many_steps_go_back_for_revision_instead_of_being_cut(self):
        script = make_script()
        script.visuals[1] = Visual("flow", "\n".join(f"step {i}" for i in range(10)), script.visuals[1].line_index)
        self.assertTrue(any("never drop one" in i for i in find_issues(script, ReviewTests.REQ)))

    def test_single_step_flow_is_dropped(self):
        script = parse_dialogue('<VISUAL type="flow">Only one</VISUAL><LINE speaker="otto">x</LINE>', "t", CAST)
        self.assertEqual(script.visuals, [])


class CleanSpokenTests(unittest.TestCase):

    def test_big_o_is_spoken(self):
        self.assertEqual(clean_spoken("O(n^2) beats O(log n)?"), "O of n squared beats O of log n?")

    def test_stage_directions_removed_but_numbers_kept(self):
        self.assertEqual(clean_spoken("Look [sighs] at [2, 7, 11]."), "Look at 2, 7, 11.")

    def test_unicode_punctuation_normalised(self):
        self.assertEqual(clean_spoken("It’s a non‑stop “thing”…"), 'It\'s a non-stop "thing"...')

    def test_markdown_removed(self):
        self.assertEqual(clean_spoken("**Really** `fast`"), "Really fast")


class ModelTests(unittest.TestCase):

    def test_json_round_trip(self):
        script = parse_dialogue(SAMPLE, "Hash maps", CAST)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.json")
            script.to_json(path)
            self.assertEqual(DialogueScript.from_json(path), script)

    def test_markup_round_trip(self):
        script = parse_dialogue(SAMPLE, "Hash maps", CAST)
        again = parse_dialogue(script.to_markup(), script.topic, CAST)
        self.assertEqual(again.lines, script.lines)
        self.assertEqual(again.visuals, script.visuals)

    def test_longest_visual_gap_counts_the_ending(self):
        script = make_script(n_lines=10, visuals_every=5)
        self.assertEqual(script.longest_visual_gap, 5)

    def test_parse_line_numbers(self):
        self.assertEqual(parse_line_numbers("2-4, 7"), [2, 3, 4, 7])
        self.assertEqual(parse_line_numbers("x"), [])


class ReviewTests(unittest.TestCase):
    REQ = ScriptRequirements(min_lines=12, max_lines=18, min_words=100, max_words=260, min_visuals=6, max_visuals=11)

    def test_good_script_has_no_issues(self):
        self.assertEqual(find_issues(make_script(), self.REQ), [])

    def test_too_short(self):
        issues = find_issues(make_script(n_lines=8), self.REQ)
        self.assertTrue(any("LINE tags" in i for i in issues))

    def test_visual_gap(self):
        issues = find_issues(make_script(visuals_every=4), self.REQ)
        self.assertTrue(any("stays on screen" in i for i in issues))

    def test_long_lines_under_one_visual_are_flagged(self):
        script = make_script()
        for line in script.lines[2:4]:
            line.text = " ".join(["word"] * 26) + "."
        self.assertTrue(any("spoken words" in i for i in find_issues(script, self.REQ)))

    def test_python_syntax_error(self):
        issues = find_issues(make_script(code="def f(:\n    return 1\nprint(f)"), self.REQ)
        self.assertTrue(any("syntax error" in i for i in issues))

    def test_stub_code(self):
        issues = find_issues(make_script(code="def f():\n    return 1"), self.REQ)
        self.assertTrue(any("stub" in i for i in issues))

    def test_highlight_out_of_range(self):
        script = make_script(code="a = 1\nb = 2\nc = a + b")
        script.visuals[2] = Visual("highlight", "5-6", script.visuals[2].line_index)
        self.assertTrue(any("do not exist" in i for i in find_issues(script, self.REQ)))

    def test_repeated_emotion(self):
        script = make_script()
        for line in script.lines[:3]:
            line.emotion = "annoyed"
        self.assertTrue(any("in a row" in i for i in find_issues(script, self.REQ)))

    def test_one_note_speaker(self):
        script = make_script()
        speaker = script.lines[1].speaker
        own_lines = [line for line in script.lines if line.speaker == speaker]
        for line in own_lines[:-1]:
            line.emotion = "annoyed"
        issues = find_issues(script, self.REQ)
        self.assertTrue(any(f"{speaker} plays" in i for i in issues), issues)

    def test_unspeakable_code_in_spoken_lines(self):
        script = make_script()
        script.lines[3].text = "Just run git merge --no-ff on main"
        script.lines[5].text = "A fast-forward merge is the client-server default"
        issues = [i for i in find_issues(script, self.REQ) if "can't say" in i]
        self.assertEqual(len(issues), 1)
        self.assertIn("[4]", issues[0])

    def test_asker_who_explains_is_flagged(self):
        script = make_script()
        for line in script.lines:
            if line.speaker == "rex":
                line.text = " ".join(["word"] * 16) + "."
        issues = find_issues(script, self.REQ)
        self.assertTrue(any("speaks" in i and "asker" in i for i in issues))
        self.assertTrue(any("explains things" in i for i in issues))

    def test_drawn_only_reels_reject_searched_images(self):
        from dataclasses import replace
        drawn_only = replace(self.REQ, allow_images=False)
        issues = find_issues(make_script(), drawn_only)
        self.assertTrue(any("only drawn visuals" in i for i in issues))
        self.assertFalse(any("only drawn visuals" in i for i in find_issues(make_script(), self.REQ)))

    def test_drawn_only_prompt_and_pipeline_requirements(self):
        from core.dialogue_pipeline import DialogueReelPipeline
        pipeline = DialogueReelPipeline(drawn_visuals_only=True)
        self.assertFalse(pipeline.requirements_for(45, ["rex", "otto"]).allow_images)
        self.assertTrue(DialogueReelPipeline().requirements_for(45, ["rex", "otto"]).allow_images)

    def test_word_budget_fits_the_target_duration(self):
        from core.dialogue_pipeline import DialogueReelPipeline
        req = DialogueReelPipeline().requirements_for(45, ["rex", "otto"])
        self.assertEqual(req.max_words, 122)      # 45 s at 2.7 words/s
        self.assertLess(req.min_words, req.max_words)

    def test_caption_equal_to_query(self):
        script = make_script()
        script.visuals[0].caption = "Hash map bucket"
        self.assertTrue(any("describes the picture" in i for i in find_issues(script, self.REQ)))

    def test_caption_that_teaches_is_fine(self):
        script = make_script()
        script.visuals[0].caption = "One jump to the value"
        self.assertFalse(any("describes the picture" in i for i in find_issues(script, self.REQ)))

    def test_borrowed_catchphrase(self):
        script = DialogueScript("T", ["michael", "dwight"], "T",
                                [DialogueLine("michael", "excited", "Is it magic?"),
                                 DialogueLine("dwight", "deadpan", "I am Beyoncé, always."),
                                 DialogueLine("michael", "proud", "I am Beyoncé, always.")])
        issues = [i for i in find_issues(script, self.REQ) if "catchphrase" in i]
        self.assertEqual(len(issues), 1)
        self.assertTrue(issues[0].startswith("Line 2: Dwight says Michael's"))

    def test_a_worn_out_joke_is_flagged_whoever_says_it(self):
        script = DialogueScript("T", ["michael", "dwight"], "T",
                                [DialogueLine("michael", "proud", "Easy in, easy out. That’s what she said!"),
                                 DialogueLine("dwight", "deadpan", "She said nothing.")])
        issues = [i for i in find_issues(script, self.REQ) if "stock joke" in i]
        self.assertEqual(len(issues), 1)
        self.assertTrue(issues[0].startswith("Line 1"))


if __name__ == "__main__":
    unittest.main()
