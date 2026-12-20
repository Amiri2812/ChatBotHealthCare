"""Offline tests for shared settings. No network or real credentials."""
import shutil
import tempfile
import unittest
from pathlib import Path

from src.common.config import PROJECT_ROOT, load_settings


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for name in ("config.yaml", "params.yaml"):
            shutil.copyfile(PROJECT_ROOT / name, self.root / name)

    def test_defaults(self):
        settings = load_settings(self.root, environ={})
        self.assertEqual(settings.languages, ("fr", "en", "ar"))
        self.assertEqual(settings.provider, "gemini")
        self.assertFalse(settings.allow_external)
        self.assertEqual(settings.corpus_path, self.root / "data/processed/medical_corpus.jsonl")
        self.assertEqual(settings.top_k, 5)

    def test_environment_precedence_and_secret_repr(self):
        (self.root / ".env").write_text(
            "GEMINI_API_KEY=fake-file-key\nLLM_PROVIDER=medgemma\n", encoding="utf-8"
        )
        settings = load_settings(self.root, environ={
            "GEMINI_API_KEY": "fake-env-key", "ALLOW_EXTERNAL_LLM": "true"
        })
        self.assertEqual(settings.provider, "medgemma")
        self.assertEqual(settings.gemini_api_key, "fake-env-key")
        self.assertTrue(settings.allow_external)
        self.assertNotIn("fake-env-key", repr(settings))

    def test_invalid_provider_and_boolean(self):
        for env in ({"LLM_PROVIDER": "invalid"}, {"ALLOW_EXTERNAL_LLM": "maybe"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                load_settings(self.root, environ=env)

    def test_invalid_top_k(self):
        path = self.root / "config.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("top_k: 5", "top_k: 11"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "top_k"):
            load_settings(self.root, environ={})

    def test_invalid_overlap(self):
        path = self.root / "params.yaml"
        path.write_text(path.read_text(encoding="utf-8").replace("overlap_tokens: 48", "overlap_tokens: 256"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlap_tokens"):
            load_settings(self.root, environ={})

    def test_unsafe_yaml_rejected(self):
        (self.root / "config.yaml").write_text("!!python/object:invalid {}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid YAML"):
            load_settings(self.root, environ={})


if __name__ == "__main__":
    unittest.main()
