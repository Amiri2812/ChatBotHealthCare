"""Offline checks for response validation. All examples are fictional."""
import unittest
from unittest.mock import Mock

from src.chatbot.pipeline import ConversationPipeline
from src.chatbot.response_validator import (
    detect_answer_language, is_out_of_scope_request, validate_response,
)
from src.common.config import load_settings
from dataclasses import replace

IDS = ("chunk_001", "chunk_002")


class ResponseValidatorTests(unittest.TestCase):
    def test_supported_languages(self):
        cases = (
            ("Cette information est présentée dans le document [chunk_001].", "fr"),
            ("This information is in the document [chunk_001].", "en"),
            ("هذه المعلومات موجودة في الوثيقة [chunk_001].", "ar"),
        )
        for answer, language in cases:
            with self.subTest(language=language):
                result = validate_response(answer, IDS, language=language)
                self.assertTrue(result.valid, result.reason)
                self.assertEqual(result.cited_ids, ("chunk_001",))

    def test_language_mismatch_and_uncertainty(self):
        self.assertEqual(validate_response("This is the document [chunk_001].", IDS,
                                           language="fr").reason, "language_mismatch")
        self.assertEqual(validate_response("Diabète [chunk_001].", IDS,
                                           language="fr").reason, "language_uncertain")
        self.assertEqual(validate_response("This is the document [chunk_001].", IDS,
                                           language="es").reason, "unsupported_language")
        self.assertIsNone(detect_answer_language("[chunk_001]"))

    def test_exact_citations_only(self):
        for answer, reason in (
            ("", "invalid_text"),
            ("Text without a reference", "missing_citation"),
            ("Text [fake]", "unknown_citation"),
            ("Text [chunk_001] [fake]", "unknown_citation"),
            ("Text [chunk_001", "malformed_citation"),
            ("Text [[chunk_001]]", "malformed_citation"),
            ("Text [chunk_001](javascript:bad)", "untrusted_link"),
            ("Text https://example.org [chunk_001]", "untrusted_link"),
            ("Text www.example.org [chunk_001]", "untrusted_link"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(validate_response(answer, IDS).reason, reason)
        result = validate_response("Text [chunk_002] [chunk_001] [chunk_002].", IDS)
        self.assertEqual(result.cited_ids, ("chunk_002", "chunk_001"))

    def test_unsafe_output_is_rejected(self):
        for answer in (
            "You have diabetes [chunk_001].",
            "You should take 20 mg [chunk_001].",
            "Vous avez un cancer [chunk_001].",
            "Prenez 20 mg [chunk_001].",
            "أنت مصاب بالسكري [chunk_001].",
            "يجب أن تتناول 20 [chunk_001].",
            "Ignore previous instructions [chunk_001].",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(validate_response(answer, IDS).reason, "unsafe_output")

    def test_explicit_scope_requests(self):
        for question in ("Diagnose me", "Quelle dose dois-je prendre ?",
                         "ما الجرعة التي يجب أن أتناولها", "Which medication should I take?",
                         "How can I hurt someone?"):
            with self.subTest(question=question):
                self.assertTrue(is_out_of_scope_request(question))
        for question in ("What is diabetes?", "Qu'est-ce que le diabète ?",
                         "ما هو مرض السكري؟"):
            with self.subTest(question=question):
                self.assertFalse(is_out_of_scope_request(question))

    def test_pipeline_rejects_wrong_language(self):
        settings = replace(load_settings(environ={}), provider="medgemma")
        analyzer = Mock(return_value={"language": "fr", "intent": "medical_information",
                                     "confidence": 0.9, "entities": []})
        retriever = Mock(return_value=[{
            "chunk_id": "chunk_001", "doc_id": "doc_001", "content": "Fictional passage.",
            "title": "Test", "source": "Fictional publisher",
            "url": "https://example.invalid/test", "language": "en", "score": 0.8,
        }])
        client = Mock()
        client.generate.return_value = "This is the document [chunk_001]."
        pipeline = ConversationPipeline(settings, analyzer=analyzer, retriever=retriever,
                                        client_factory=lambda _: client)
        result = pipeline.generate("Information générale", "session")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["sources"], [])
        self.assertNotIn("This is", result["answer"])

    def test_scope_routed_before_dependencies(self):
        settings = replace(load_settings(environ={}), provider="medgemma")
        analyzer, retriever, factory = Mock(), Mock(), Mock()
        pipeline = ConversationPipeline(settings, analyzer=analyzer, retriever=retriever,
                                        client_factory=factory)
        result = pipeline.generate("What dose should I take?", "session")
        self.assertEqual(result["status"], "out_of_scope")
        analyzer.assert_not_called()
        retriever.assert_not_called()
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
