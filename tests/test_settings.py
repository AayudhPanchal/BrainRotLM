"""Settings: the LLM that will be used is validated at start-up."""

import unittest

from pydantic import ValidationError

from config.settings import SettingValidator


def make(**env):
    # _env_file=None: ignore the developer's .env so tests are deterministic
    return SettingValidator(_env_file=None, **env)


class SettingsTests(unittest.TestCase):

    def test_provider_resolution(self):
        self.assertEqual(make(ENV="LOCAL").llm_provider, "ollama")
        self.assertEqual(make(ENV="CLOUD", GROQ_API_KEY="k").llm_provider, "groq")
        self.assertEqual(make(ENV="LOCAL", LLM_PROVIDER="groq", GROQ_API_KEY="k").llm_provider, "groq")

    def test_groq_without_key_fails_fast(self):
        with self.assertRaises(ValidationError):
            make(ENV="LOCAL", LLM_PROVIDER="groq")

    def test_cloud_no_longer_requires_pinecone(self):
        make(ENV="CLOUD", GROQ_API_KEY="k")  # reels don't use a vector store


if __name__ == "__main__":
    unittest.main()
