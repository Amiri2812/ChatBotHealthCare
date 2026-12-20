"""Offline boundary tests. No NLP model is loaded."""
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

from src.chatbot.nlp_adapter import NLPContractError, NLPUnavailableError, analyze_question

MOCK = Path(__file__).resolve().parents[1] / "fixtures" / "mock_services.py"


class NLPAdapterTests(unittest.TestCase):
    def test_shared_mock_three_languages(self):
        analyzer = runpy.run_path(str(MOCK))["analyze_text"]
        for text, language in (("Bonjour", "fr"), ("Hello", "en"), ("مرحبا", "ar")):
            with self.subTest(language=language):
                result = analyze_question(text, analyzer=analyzer)
                self.assertEqual(result["language"], language)
                self.assertEqual(result["intent"], "greeting")
                self.assertEqual(result["confidence"], result["intent_confidence"])

    def test_uncertain_intent(self):
        result = analyze_question("Hello", analyzer=lambda _: {
            "language": "en", "intent": "greeting", "confidence": 0.3, "entities": []
        })
        self.assertEqual(result["intent"], "unknown")

    def test_original_offsets(self):
        text = "Le diabète"
        result = analyze_question(text, analyzer=lambda _: {
            "language": "fr", "intent": "medical_information", "intent_confidence": 0.9,
            "entities": [{"text": "diabète", "label": "CONDITION", "start": 3, "end": 10}]
        })
        self.assertEqual(result["entities"][0]["text"], "diabète")

    def test_invalid_results(self):
        base = {"language": "en", "intent": "greeting", "confidence": 0.9, "entities": []}
        for change in ({"language": "xx"}, {"confidence": float("nan")},
                       {"confidence": True}, {"original_text": "other"},
                       {"entities": [{"text": "wrong", "label": "X", "start": 0, "end": 2}]}):
            with self.subTest(change=change), self.assertRaises(NLPContractError):
                analyze_question("Hello", analyzer=lambda _, r={**base, **change}: r)

    def test_failure_is_explicit_and_sanitized(self):
        def broken(_):
            raise RuntimeError("private text")
        with self.assertRaises(NLPUnavailableError) as caught:
            analyze_question("Hello", analyzer=broken)
        self.assertNotIn("private", str(caught.exception))

    def test_missing_public_function(self):
        with patch("src.nlp.pipeline", create=True):
            # A module without the agreed function must never yield a fake result.
            import sys
            with patch.dict(sys.modules, {"src.nlp.pipeline": None}):
                with self.assertRaises(NLPUnavailableError):
                    analyze_question("Hello")

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            analyze_question(" ")
        with self.assertRaises(ValueError):
            analyze_question("Hello", min_confidence=1.1)


if __name__ == "__main__":
    unittest.main()
