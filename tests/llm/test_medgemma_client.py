"""Offline tests: no torch import, downloads or real model inference."""
import unittest
import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.common.config import load_settings
from src.llm.base import LLMConfigurationError, LLMGenerationError, LLMUnavailableError
from src.llm.medgemma_client import MedGemmaClient
from src.llm.local_backends import LocalBackendSettings


class MedGemmaTests(unittest.TestCase):
    def setUp(self):
        backend_patch = patch(
            "src.llm.medgemma_client.load_local_backend_settings",
            return_value=LocalBackendSettings(),
        )
        backend_patch.start()
        self.addCleanup(backend_patch.stop)
        self.settings = load_settings(environ={})
        self.client = MedGemmaClient(self.settings)
        self.torch = SimpleNamespace(inference_mode=nullcontext)
        self.processor = MagicMock()
        self.model = MagicMock()
        self.model.device = "cpu"
        self.inputs = MagicMock()
        self.inputs.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 3))}
        # A mapping is required for **inputs and a .to method for device transfer.
        class Inputs(dict):
            def to(inner, device):
                self.assertEqual(device, "cpu")
                return inner
        self.processor.apply_chat_template.return_value = Inputs(
            input_ids=SimpleNamespace(shape=(1, 3))
        )
        self.model.generate.return_value = [[10, 11, 12, 20, 21]]
        self.processor.decode.return_value = "  Fictional answer  "
        self.runtime = (self.torch, self.processor, self.model)

    def test_lazy_load_and_reuse_for_three_languages(self):
        with patch.object(self.client, "_load_model", return_value=self.runtime) as loader:
            loader.assert_not_called()
            for question in ("Question fictive", "Fictional question", "سؤال خيالي"):
                result = self.client.generate(system_prompt="Test instructions", user_prompt=question)
                self.assertEqual(result, "Fictional answer")
                messages = self.processor.apply_chat_template.call_args.args[0]
                self.assertEqual(messages[0]["role"], "system")
                self.assertEqual(messages[1]["content"][0]["text"], question)
                self.processor.decode.assert_called_with([20, 21], skip_special_tokens=True)
            loader.assert_called_once()
        self.assertEqual(self.model.generate.call_count, 3)

    def test_greedy_when_temperature_zero(self):
        client = MedGemmaClient(replace(self.settings, temperature=0))
        with patch.object(client, "_load_model", return_value=self.runtime):
            client.generate(system_prompt="System", user_prompt="Fictional")
        options = self.model.generate.call_args.kwargs
        self.assertFalse(options["do_sample"])
        self.assertNotIn("temperature", options)

    def test_empty_prompt_never_loads(self):
        with patch.object(self.client, "_load_model") as loader:
            with self.assertRaises(LLMGenerationError):
                self.client.generate(system_prompt=" ", user_prompt="test")
            loader.assert_not_called()

    def test_cpu_loader_options(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), float32="fp32")
        processor_type, model_type = MagicMock(), MagicMock()
        transformers = SimpleNamespace(
            AutoProcessor=processor_type, AutoModelForImageTextToText=model_type
        )
        settings = replace(self.settings, local_files_only=True, hf_token="fake-token")
        client = MedGemmaClient(settings)
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            loaded_torch, processor, model = client._load_model()
        self.assertIs(loaded_torch, torch)
        self.assertIs(processor, processor_type.from_pretrained.return_value)
        self.assertIs(model, model_type.from_pretrained.return_value)
        options = model_type.from_pretrained.call_args.kwargs
        self.assertEqual(options["device_map"], {"": "cpu"})
        self.assertTrue(options["local_files_only"])
        self.assertFalse(options["trust_remote_code"])
        self.assertEqual(options["token"], "fake-token")
        model.eval.assert_called_once()

    def test_invalid_device(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        transformers = SimpleNamespace(AutoProcessor=MagicMock(), AutoModelForImageTextToText=MagicMock())
        client = MedGemmaClient(replace(self.settings, medgemma_device="invalid"))
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            with self.assertRaises(LLMConfigurationError):
                client._load_model()

    def test_loading_failure_propagates(self):
        with patch.object(self.client, "_load_model", side_effect=LLMUnavailableError("Unavailable")):
            with self.assertRaises(LLMUnavailableError):
                self.client.generate(system_prompt="System", user_prompt="Fictional")

    def test_generation_failure_is_sanitized(self):
        self.model.generate.side_effect = RuntimeError("private marker")
        with patch.object(self.client, "_load_model", return_value=self.runtime):
            with self.assertRaises(LLMGenerationError) as caught:
                self.client.generate(system_prompt="System", user_prompt="Fictional")
        self.assertNotIn("private marker", str(caught.exception))

    def test_empty_output(self):
        self.processor.decode.return_value = " "
        with patch.object(self.client, "_load_model", return_value=self.runtime):
            with self.assertRaises(LLMGenerationError):
                self.client.generate(system_prompt="System", user_prompt="Fictional")


if __name__ == "__main__":
    unittest.main()
