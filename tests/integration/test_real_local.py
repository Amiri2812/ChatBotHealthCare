"""Opt-in local smoke test. Requires the real NLP, RAG index and local LLM."""
from dataclasses import replace
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import create_app
from src.chatbot.pipeline import ConversationPipeline
from src.common.config import load_settings


@unittest.skipUnless(os.environ.get("CHATBOT_REAL_SMOKE") == "1",
                     "Real local smoke test not enabled")
class RealLocalSmokeTests(unittest.TestCase):
    def test_local_multilingual_flow(self):
        # Do not use Gemini. Hugging Face models must already be cached.
        offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "ANONYMIZED_TELEMETRY": "False"}
        with patch.dict(os.environ, offline):
            settings = replace(load_settings(), provider="medgemma",
                               allow_external=False, local_files_only=True)
            self.assertTrue(settings.corpus_path.is_file(), "Medical corpus is missing")
            self.assertTrue((settings.vectorstore_path / "selected_rag.json").is_file(),
                            "Calibrated RAG configuration is missing")
            try:
                from src.nlp.pipeline import analyze_text
            except ImportError:
                self.fail("NLP team must provide src.nlp.pipeline.analyze_text first")
            self.assertTrue(callable(analyze_text))

            def factory(*, memory):
                return ConversationPipeline(settings, memory=memory)

            with TestClient(create_app(pipeline_factory=factory)) as client:
                session = client.post("/api/sessions", json={"remember": False}).json()
                headers = {"X-Session-Token": session["session_token"]}
                questions = {
                    "fr": "Qu’est-ce que le diabète ?",
                    "en": "What is diabetes?",
                    "ar": "ما هو مرض السكري؟",
                }
                for language, question in questions.items():
                    with self.subTest(language=language):
                        response = client.post("/api/chat", headers=headers, json={
                            "session_id": session["session_id"], "message": question,
                            "language": language,
                        })
                        self.assertEqual(response.status_code, 200,
                                         "Local pipeline failed; check NLP, RAG and LLM readiness")
                        data = response.json()
                        self.assertEqual(data["status"], "answered",
                                         "No validated answer; review retrieval and validation")
                        self.assertEqual(data["language"], language)
                        self.assertTrue(data["sources"], "Expected cited sources")


if __name__ == "__main__":
    unittest.main()
