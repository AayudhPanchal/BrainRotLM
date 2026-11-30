"""Image judge: answer parsing and fail-open behaviour (LLM stubbed)."""

import unittest
from types import SimpleNamespace

from services.image_judge import ImageJudge

RESULTS = [{"title": f"Result {i}", "url": f"https://site{i}.com/page", "image": f"https://site{i}.com/{i}.png"}
           for i in range(1, 5)]


class FakeLLM:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.prompts = answer, error, []

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        if self.error:
            raise self.error
        return SimpleNamespace(content=self.answer)


class ImageJudgeTests(unittest.TestCase):

    def test_picks_are_returned_best_first(self):
        picked = ImageJudge(FakeLLM("3, 1")).choose(RESULTS, "Caption", "Line")
        self.assertEqual([r["title"] for r in picked], ["Result 3", "Result 1"])

    def test_none_means_no_image(self):
        self.assertEqual(ImageJudge(FakeLLM("NONE")).choose(RESULTS, "Caption"), [])

    def test_errors_and_nonsense_fall_back_to_keyword_ranking(self):
        self.assertEqual(ImageJudge(FakeLLM(error=RuntimeError("down"))).choose(RESULTS, "c"), RESULTS)
        self.assertEqual(ImageJudge(FakeLLM("I like turtles")).choose(RESULTS, "c"), RESULTS)

    def test_out_of_range_numbers_are_ignored(self):
        picked = ImageJudge(FakeLLM("9, 2, 2")).choose(RESULTS, "c")
        self.assertEqual([r["title"] for r in picked], ["Result 2"])

    def test_prompt_contains_caption_context_and_domains(self):
        llm = FakeLLM("1")
        ImageJudge(llm).choose(RESULTS, "Half-open connection", "skipping the final ACK")
        self.assertIn("Half-open connection", llm.prompts[0])
        self.assertIn("skipping the final ACK", llm.prompts[0])
        self.assertIn("site1.com", llm.prompts[0])


if __name__ == "__main__":
    unittest.main()
