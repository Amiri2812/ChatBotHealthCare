"""Offline smoke tests for shared fictional fixtures. No external services."""
import json
import math
import runpy
import unittest
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from src.common.schemas import (
    ChatRequest, ChatResponse, Entity, MedicalDocument, NLPAnalysis,
    RetrievedPassage, RetrievalQuery, SourceReference,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "shared_contract.json"
LANGUAGES = {"fr", "en", "ar"}


class SharedContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_documents(self):
        docs = self.data["documents"]
        self.assertEqual({doc["language"] for doc in docs}, LANGUAGES)
        self.assertEqual(len({doc["doc_id"] for doc in docs}), len(docs))
        for doc in docs:
            self.assertTrue(MedicalDocument.__required_keys__ <= doc.keys())
            for key in ("doc_id", "title", "content", "source", "category"):
                self.assertTrue(isinstance(doc[key], str) and doc[key].strip())
            self.assertEqual(urlparse(doc["url"]).hostname, "example.invalid")
            self.assertEqual(doc["source"], "MOCK")
            date.fromisoformat(doc["retrieved_at"])
            if doc["updated_at"] is not None:
                date.fromisoformat(doc["updated_at"])

    def test_retrieval_queries(self):
        ids = {doc["doc_id"] for doc in self.data["documents"]}
        queries = self.data["retrieval_queries"]
        self.assertEqual(len({q["query_id"] for q in queries}), len(queries))
        for query in queries:
            self.assertTrue(RetrievalQuery.__required_keys__ <= query.keys())
            self.assertTrue(query["question"].strip())
            self.assertIn(query["language"], LANGUAGES)
            self.assertIn(query["split"], {"validation", "test"})
            self.assertLessEqual(set(query["relevant_doc_ids"]), ids)

    def test_passages(self):
        docs = {doc["doc_id"]: doc for doc in self.data["documents"]}
        for passage in self.data["passages"]:
            self.assertTrue(RetrievedPassage.__required_keys__ <= passage.keys())
            doc = docs[passage["doc_id"]]
            for key in ("title", "source", "url", "language"):
                self.assertEqual(passage[key], doc[key])
            self.assertTrue(passage["content"])
            self.assertTrue(math.isfinite(passage["score"]))

    def test_nlp(self):
        nlp = self.data["nlp"]
        self.assertTrue(NLPAnalysis.__required_keys__ <= nlp.keys())
        self.assertIn(nlp["language"], LANGUAGES)
        self.assertTrue(0 <= nlp["intent_confidence"] <= 1)
        for entity in nlp["entities"]:
            self.assertTrue(Entity.__required_keys__ <= entity.keys())
            self.assertTrue(0 <= entity["start"] < entity["end"] <= len(nlp["original_text"]))
            self.assertEqual(nlp["original_text"][entity["start"]:entity["end"]], entity["text"])

    def test_mock_services(self):
        mocks = runpy.run_path(str(FIXTURE.with_name("mock_services.py")))
        self.assertEqual(mocks["analyze_text"]("مرحبا")["language"], "ar")
        query = self.data["retrieval_queries"][0]
        passages = mocks["retrieve"](query["question"], query["language"])
        self.assertEqual(passages[0]["doc_id"], "mock_fr_001")
        self.assertEqual(mocks["retrieve"]("unmatched", "en"), [])
        with self.assertRaises(ValueError):
            mocks["retrieve"]("", "fr")

    def test_chat(self):
        request, response = self.data["chat_request"], self.data["chat_response"]
        self.assertTrue(ChatRequest.__required_keys__ <= request.keys())
        self.assertTrue(ChatResponse.__required_keys__ <= response.keys())
        self.assertTrue(request["message"].strip())
        self.assertEqual(request["session_id"], response["session_id"])
        self.assertIn(response["language"], LANGUAGES)
        self.assertIn(response["status"], {
            "answered", "emergency", "insufficient_evidence", "out_of_scope", "error"
        })
        self.assertGreaterEqual(response["response_time_ms"], 0)
        for source in response["sources"]:
            self.assertTrue(SourceReference.__required_keys__ <= source.keys())


if __name__ == "__main__":
    unittest.main()
