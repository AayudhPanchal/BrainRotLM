"""Settings: everything is local by default."""

import unittest

from config.settings import SettingValidator


def make(**env):
    # _env_file=None: ignore the developer's .env so tests are deterministic
    return SettingValidator(_env_file=None, **env)


class SettingsTests(unittest.TestCase):

    def test_defaults_are_local(self):
        settings = make()
        self.assertTrue(settings.OLLAMA_BASE_URL.startswith("http://localhost"))
        self.assertEqual(settings.IMAGE_SOURCE, "generate")

    def test_the_writer_is_local_unless_asked_otherwise(self):
        self.assertEqual(make().LLM_PROVIDER, "ollama")
        self.assertEqual(make().llm_model, make().OLLAMA_MODEL_NAME)
        self.assertEqual(make(LLM_PROVIDER="groq", GROQ_API_KEY="test").llm_model, make().GROQ_MODEL_NAME)

    def test_the_cloud_writer_needs_a_key(self):
        with self.assertRaises(ValueError):
            make(LLM_PROVIDER="groq", GROQ_API_KEY=None)

    def test_the_ablated_script_settings_keep_todays_values(self):
        settings = make()
        self.assertEqual((settings.SCRIPT_TEMPERATURE, settings.REVIEW_TEMPERATURE, settings.WRITER_THINKING,
                          settings.THINKING_REPLY_TOKENS, settings.WORDS_PER_LINE), (0.8, 0.2, False, 8192, 13))
        self.assertEqual(make(WORDS_PER_LINE="10", WRITER_THINKING="true").WORDS_PER_LINE, 10)

    def test_env_overrides_the_model(self):
        self.assertEqual(make(OLLAMA_MODEL_NAME="llama3.2:latest").OLLAMA_MODEL_NAME, "llama3.2:latest")


if __name__ == "__main__":
    unittest.main()
