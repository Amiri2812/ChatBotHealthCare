"""Offline tests of local server selection and HTTP contracts."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from src.common.config import load_settings
from src.llm.base import LLMConfigurationError, LLMGenerationError, LLMUnavailableError
from src.llm.local_backends import LocalBackendSettings, load_local_backend_settings
from src.llm.medgemma_client import MedGemmaClient


class LocalBackendTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(environ={})
        self.local = LocalBackendSettings()
        self.session = MagicMock()
        self.session.__enter__.return_value = self.session
        self.response = self.session.post.return_value
        self.response.status_code = 200

    def generate(self, backend, **overrides):
        local = replace(self.local, backend=backend, **overrides)
        client = MedGemmaClient(self.settings, backend_settings=local)
        return client.generate(system_prompt="Test system", user_prompt="Fictional question")

    def test_env_precedence_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / ".env").write_text(
                "MEDGEMMA_BACKEND=ollama\nOLLAMA_MODEL=medgemma:4b\n", encoding="utf-8"
            )
            settings = load_local_backend_settings(root, environ={"MEDGEMMA_BACKEND": "llama_cpp"})
            self.assertEqual(settings.backend, "llama_cpp")
            self.assertEqual(settings.ollama_model, "medgemma:4b")
            for env in ({"MEDGEMMA_BACKEND": "unknown"}, {"LOCAL_LLM_TIMEOUT_SECONDS": "0"}):
                with self.assertRaises(LLMConfigurationError):
                    load_local_backend_settings(root, environ=env)

    @patch("requests.Session")
    def test_llama_cpp_request(self, session):
        session.return_value = self.session
        self.response.json.return_value = {"choices": [{"message": {"content": " Answer "}}]}
        self.assertEqual(self.generate("llama_cpp"), "Answer")
        args, kwargs = self.session.post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(kwargs["json"]["model"], "medgemma")
        self.assertEqual(kwargs["json"]["messages"][0]["role"], "system")
        self.assertFalse(kwargs["allow_redirects"])
        self.assertFalse(self.session.trust_env)

    @patch("requests.Session")
    def test_ollama_request(self, session):
        session.return_value = self.session
        self.response.json.return_value = {"message": {"content": "Answer"}}
        self.assertEqual(self.generate("ollama"), "Answer")
        args, kwargs = self.session.post.call_args
        self.assertEqual(args[0], "http://127.0.0.1:11434/api/chat")
        self.assertEqual(kwargs["json"]["model"], "medgemma:4b")
        self.assertEqual(kwargs["json"]["options"]["num_predict"], self.settings.max_output_tokens)
        self.assertFalse(kwargs["json"]["stream"])

    @patch("requests.Session")
    def test_external_addresses_and_cloud_models_rejected(self, session):
        for url in ("http://example.com:8080", "http://127.0.0.1@evil.example",
                    "http://127.0.0.1/path", "file:///tmp/model", "http://127.0.0.1:99999"):
            with self.subTest(url=url), self.assertRaises(LLMConfigurationError):
                self.generate("llama_cpp", llama_cpp_url=url)
        with self.assertRaises(LLMConfigurationError):
            self.generate("ollama", ollama_model="model:cloud")
        session.assert_not_called()

    @patch("requests.Session")
    def test_errors_and_empty_responses(self, session):
        session.return_value = self.session
        self.session.post.side_effect = requests.Timeout("private")
        with self.assertRaises(LLMUnavailableError) as caught:
            self.generate("ollama")
        self.assertNotIn("private", str(caught.exception))
        self.session.post.side_effect = None
        for status, error in ((302, LLMGenerationError), (403, LLMConfigurationError),
                              (429, LLMUnavailableError), (503, LLMUnavailableError)):
            self.response.status_code = status
            with self.assertRaises(error):
                self.generate("ollama")
        self.response.status_code = 200
        self.response.json.return_value = {"message": {"content": ""}}
        with self.assertRaises(LLMGenerationError):
            self.generate("ollama")
        self.response.json.return_value = {}
        with self.assertRaises(LLMGenerationError):
            self.generate("llama_cpp")


if __name__ == "__main__":
    unittest.main()
