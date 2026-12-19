"""Gemini adapter tests using the real SDK types and a mocked client."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors
from httpx2 import ConnectError

from src.common.config import load_settings
from src.llm.base import LLMConfigurationError, LLMGenerationError, LLMUnavailableError
from src.llm.gemini_client import GeminiClient


class GeminiTests(unittest.TestCase):
    def setUp(self):
        self.settings = replace(
            load_settings(environ={}), allow_external=True, gemini_api_key="fake-test-key"
        )

    def generate(self, settings=None):
        return GeminiClient(settings or self.settings).generate(
            system_prompt="Fictional test instructions", user_prompt="Fictional question"
        )

    @patch("google.genai.Client")
    def test_disabled_or_missing_key_never_calls_sdk(self, sdk):
        for settings in (
            replace(self.settings, allow_external=False),
            replace(self.settings, gemini_api_key=""),
        ):
            with self.subTest(settings=settings), self.assertRaises(LLMConfigurationError):
                self.generate(settings)
        sdk.assert_not_called()

    @patch("google.genai.Client")
    def test_success(self, sdk):
        client = sdk.return_value
        client.models.generate_content.return_value = SimpleNamespace(text="  Test answer  ")
        self.assertEqual(self.generate(), "Test answer")
        options = sdk.call_args.kwargs["http_options"]
        self.assertEqual(options.timeout, self.settings.timeout_seconds * 1000)
        self.assertEqual(options.retry_options.attempts, 1)
        call = client.models.generate_content.call_args.kwargs
        self.assertEqual(call["model"], self.settings.gemini_model)
        self.assertEqual(call["contents"], "Fictional question")
        self.assertEqual(call["config"].system_instruction, "Fictional test instructions")
        self.assertEqual(call["config"].max_output_tokens, self.settings.max_output_tokens)
        client.close.assert_called_once()

    @patch("google.genai.Client")
    def test_sampling_for_configurable_models(self, sdk):
        sdk.return_value.models.generate_content.return_value = SimpleNamespace(text="Test")
        for model, expected in (("gemini-2.5-flash", None),
                                ("gemini-3.5-flash-lite", None),
                                ("other-configured-model", self.settings.temperature)):
            self.generate(replace(self.settings, gemini_model=model))
            config = sdk.return_value.models.generate_content.call_args.kwargs["config"]
            self.assertEqual(config.temperature, expected)

    @patch("google.genai.Client")
    def test_empty_response(self, sdk):
        sdk.return_value.models.generate_content.return_value = SimpleNamespace(text=None)
        with self.assertRaises(LLMGenerationError):
            self.generate()
        sdk.return_value.close.assert_called_once()

    @patch("google.genai.Client")
    def test_api_errors_are_sanitized(self, sdk):
        for code, expected in ((403, LLMConfigurationError), (429, LLMUnavailableError),
                               (503, LLMUnavailableError), (400, LLMGenerationError)):
            sdk.return_value.models.generate_content.side_effect = errors.ClientError(
                code, {"error": {"message": "sensitive-test-marker"}}
            )
            with self.subTest(code=code), self.assertRaises(expected) as caught:
                self.generate()
            self.assertNotIn("sensitive-test-marker", str(caught.exception))

    @patch("google.genai.Client")
    def test_network_error(self, sdk):
        sdk.return_value.models.generate_content.side_effect = ConnectError("private")
        with self.assertRaises(LLMUnavailableError) as caught:
            self.generate()
        self.assertNotIn("private", str(caught.exception))
        sdk.return_value.close.assert_called_once()

    @patch("google.genai.Client")
    def test_blank_prompt(self, sdk):
        with self.assertRaises(LLMGenerationError):
            GeminiClient(self.settings).generate(system_prompt=" ", user_prompt="test")
        sdk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
