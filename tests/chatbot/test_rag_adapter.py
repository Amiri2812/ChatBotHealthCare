"""Offline contract tests for retrieval integration."""
import unittest
from unittest.mock import Mock

from src.chatbot.rag_adapter import RAGContractError, RAGUnavailableError, retrieve_evidence


def passage():
    return {
        "chunk_id": "doc_001_0", "doc_id": "doc_001", "content": "Fictional test passage",
        "title": "Test", "source": "Fictional test publisher",
        "url": "https://example.org/fictional-test", "language": "en", "score": 0.7,
    }


class RAGAdapterTests(unittest.TestCase):
    def test_success_and_cross_language(self):
        retriever = Mock(return_value=[passage()])
        result = retrieve_evidence("Question fictive", "fr", 3, retriever=retriever)
        retriever.assert_called_once_with(query="Question fictive", language="fr", top_k=3)
        self.assertEqual(result[0]["language"], "en")
        self.assertEqual(result[0]["score"], 0.7)

    def test_no_evidence(self):
        self.assertEqual(retrieve_evidence("Test", "ar", retriever=Mock(return_value=[])), [])

    def test_failure_distinguished_from_no_evidence(self):
        with self.assertRaises(RAGUnavailableError) as caught:
            retrieve_evidence("Test", "en", retriever=Mock(side_effect=RuntimeError("private")))
        self.assertNotIn("private", str(caught.exception))

    def test_invalid_passages(self):
        for changes in ({"source": "MOCK"}, {"score": float("nan")}, {"score": True},
                        {"url": "file:///private"}, {"chunk_id": "bad]id"},
                        {"content": ""}, {"language": "xx"}):
            with self.subTest(changes=changes), self.assertRaises(RAGContractError):
                retrieve_evidence("Test", "en", retriever=Mock(return_value=[{**passage(), **changes}]))
        with self.assertRaises(RAGContractError):
            retrieve_evidence("Test", "en", retriever=Mock(return_value=[passage(), passage()]))

    def test_invalid_inputs(self):
        retriever = Mock()
        for query, language, k in (("", "en", 1), ("Test", "xx", 1),
                                   ("Test", "en", 0), ("Test", "en", True), ("Test", "en", 11)):
            with self.assertRaises(ValueError):
                retrieve_evidence(query, language, k, retriever=retriever)
        retriever.assert_not_called()


if __name__ == "__main__":
    unittest.main()
