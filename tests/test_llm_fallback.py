import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as app_module  # noqa: E402


class LlmFallbackTests(unittest.TestCase):
    def setUp(self):
        app_module._mistral_llm = None
        app_module._cached_mistral_config = None
        app_module._groq_llm = None
        app_module._cached_groq_config = None
        app_module._gemini_llm = None
        app_module._cached_gemini_config = None
        app_module._exhausted_providers.clear()

    def test_first_tier_mistral_succeeds_without_calling_groq_or_gemini(self):
        mistral_mock = MagicMock()
        mistral_mock.invoke.return_value = SimpleNamespace(content="Mistral answer")
        groq_mock = MagicMock()
        gemini_mock = MagicMock()

        with patch.object(app_module, "_reload_env"), \
             patch.object(app_module, "_get_mistral_llm", return_value=mistral_mock), \
             patch.object(app_module, "_get_groq_llm", return_value=groq_mock), \
             patch.object(app_module, "_get_gemini_llm", return_value=gemini_mock):
            result = app_module.get_llm().invoke("prompt-1")

        self.assertEqual(result.content, "Mistral answer")
        mistral_mock.invoke.assert_called_once_with("prompt-1")
        groq_mock.invoke.assert_not_called()
        gemini_mock.invoke.assert_not_called()
        self.assertEqual(app_module._exhausted_providers, set())

    def test_mistral_failure_falls_back_to_groq_and_stays_sticky(self):
        mistral_mock = MagicMock()
        mistral_mock.invoke.side_effect = RuntimeError("Error response 429: rate limit exceeded")
        groq_mock = MagicMock()
        groq_mock.invoke.side_effect = [
            SimpleNamespace(content="Groq answer 1"),
            SimpleNamespace(content="Groq answer 2"),
        ]
        gemini_mock = MagicMock()

        with patch.object(app_module, "_reload_env"), \
             patch.object(app_module, "_get_mistral_llm", return_value=mistral_mock), \
             patch.object(app_module, "_get_groq_llm", return_value=groq_mock), \
             patch.object(app_module, "_get_gemini_llm", return_value=gemini_mock):
            res1 = app_module.get_llm().invoke("prompt-1")
            res2 = app_module.get_llm().invoke("prompt-2")

        self.assertEqual(res1.content, "Groq answer 1")
        self.assertEqual(res2.content, "Groq answer 2")
        self.assertEqual(app_module._exhausted_providers, {"mistral"})
        mistral_mock.invoke.assert_called_once_with("prompt-1")
        self.assertEqual(groq_mock.invoke.call_count, 2)
        gemini_mock.invoke.assert_not_called()

    def test_mistral_and_groq_failure_falls_back_to_gemini_and_stays_sticky(self):
        mistral_mock = MagicMock()
        mistral_mock.invoke.side_effect = RuntimeError("Mistral 402 billing required")
        groq_mock = MagicMock()
        groq_mock.invoke.side_effect = RuntimeError("Groq 429 rate limit exceeded")
        gemini_mock = MagicMock()
        gemini_mock.invoke.side_effect = [
            SimpleNamespace(content="Gemini answer 1"),
            SimpleNamespace(content="Gemini answer 2"),
        ]

        with patch.object(app_module, "_reload_env"), \
             patch.object(app_module, "_get_mistral_llm", return_value=mistral_mock), \
             patch.object(app_module, "_get_groq_llm", return_value=groq_mock), \
             patch.object(app_module, "_get_gemini_llm", return_value=gemini_mock):
            res1 = app_module.get_llm().invoke("prompt-1")
            res2 = app_module.get_llm().invoke("prompt-2")

        self.assertEqual(res1.content, "Gemini answer 1")
        self.assertEqual(res2.content, "Gemini answer 2")
        self.assertEqual(app_module._exhausted_providers, {"mistral", "groq"})
        mistral_mock.invoke.assert_called_once_with("prompt-1")
        groq_mock.invoke.assert_called_once_with("prompt-1")
        self.assertEqual(gemini_mock.invoke.call_count, 2)

    def test_missing_mistral_and_groq_keys_fall_back_to_gemini(self):
        gemini_mock = MagicMock()
        gemini_mock.invoke.return_value = SimpleNamespace(content="Gemini answer")

        with patch.object(app_module, "_reload_env"), \
             patch.dict(
                 os.environ,
                 {"MISTRAL_API_KEY": "", "GROQ_API_KEY": "", "GEMINI_API_KEY": "fake-gemini"},
                 clear=False,
             ), \
             patch.object(app_module, "init_chat_model", return_value=gemini_mock) as init_gemini:
            res = app_module.get_llm().invoke("prompt-1")

        self.assertEqual(res.content, "Gemini answer")
        init_gemini.assert_called_once_with("gemini-2.5-flash", model_provider="google_genai", api_key="fake-gemini")
        gemini_mock.invoke.assert_called_once_with("prompt-1")

    def test_missing_mistral_uses_groq_as_second_tier(self):
        groq_mock = MagicMock()
        groq_mock.invoke.return_value = SimpleNamespace(content="Groq tier 2 answer")
        gemini_mock = MagicMock()

        with patch.object(app_module, "_reload_env"), \
             patch.dict(
                 os.environ,
                 {"MISTRAL_API_KEY": "", "GROQ_API_KEY": "fake-groq", "GEMINI_API_KEY": "fake-gemini"},
                 clear=False,
             ), \
             patch.object(app_module, "ChatGroq", return_value=groq_mock) as chat_groq_cls, \
             patch.object(app_module, "_get_gemini_llm", return_value=gemini_mock):
            res = app_module.get_llm().invoke("prompt-1")

        self.assertEqual(res.content, "Groq tier 2 answer")
        chat_groq_cls.assert_called_once_with(model="openai/gpt-oss-120b", api_key="fake-groq", max_retries=2)
        groq_mock.invoke.assert_called_once_with("prompt-1")
        gemini_mock.invoke.assert_not_called()

    def test_format_user_error_messages(self):
        missing_msg = app_module._format_user_error(
            ValueError("API key is missing. Please set MISTRAL_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY in the .env file."),
            "default",
        )
        self.assertIn("MISTRAL_API_KEY", missing_msg)
        self.assertIn("GROQ_API_KEY", missing_msg)
        self.assertIn("GEMINI_API_KEY", missing_msg)

        quota_msg = app_module._format_user_error(RuntimeError("429 RESOURCE_EXHAUSTED"), "default")
        self.assertIn("Mistral", quota_msg)
        self.assertIn("Groq", quota_msg)
        self.assertIn("Gemini", quota_msg)

        auth_msg = app_module._format_user_error(RuntimeError("401 unauthorized invalid api key"), "default")
        self.assertIn("authentication failed", auth_msg.lower())


if __name__ == "__main__":
    unittest.main()
