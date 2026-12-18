"""Offline tests for provider selection and the common interface."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from src.common.config import load_settings
from src.llm.base import LLMClient, LLMConfigurationError, LLMError, LLMUnavailableError
from src.llm.factory import create_llm


class FakeClient:
    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return "fictional response"


class FactoryTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(environ={})

    def test_gemini_selection(self):
        from src.llm.gemini_client import GeminiClient

        config = replace(self.settings, provider="gemini")
        client = create_llm(config)
        self.assertIsInstance(client, GeminiClient)
        self.assertIsInstance(client, LLMClient)
        self.assertIs(client.settings, config)

    def test_medgemma_selection(self):
        from src.llm.medgemma_client import MedGemmaClient

        config = replace(self.settings, provider="medgemma")
        client = create_llm(config)
        self.assertIsInstance(client, MedGemmaClient)
        self.assertIsInstance(client, LLMClient)
        self.assertIs(client.settings, config)

    def test_unknown_provider(self):
        with self.assertRaises(LLMConfigurationError):
            create_llm(replace(self.settings, provider="unknown"))

    def test_default_settings_are_loaded(self):
        with patch("src.llm.factory.load_settings", return_value=self.settings) as loader:
            create_llm()
        loader.assert_called_once_with()

    def test_unimplemented_adapters_fail_explicitly(self):
        for provider in ("gemini", "medgemma"):
            with self.subTest(provider=provider):
                client = create_llm(replace(self.settings, provider=provider))
                with self.assertRaises(LLMUnavailableError) as caught:
                    client.generate(system_prompt="test", user_prompt="fictional")
                self.assertIsInstance(caught.exception, LLMError)

    def test_fake_implements_protocol(self):
        client = FakeClient()
        self.assertIsInstance(client, LLMClient)
        self.assertEqual(
            client.generate(system_prompt="test", user_prompt="fictional"),
            "fictional response",
        )


if __name__ == "__main__":
    unittest.main()
