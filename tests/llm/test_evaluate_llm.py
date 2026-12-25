"""Offline tests for comparative evaluation. No real model or network calls."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from src.common.config import load_settings
from src.llm.base import LLMUnavailableError
from src.llm.evaluate_llm import (
    CONFIGS, check_manifest, citations_match, file_hash, load_cases,
    run_experiment, summarize, write_run,
)

CASE = {"id": "qa_001", "language": "fr", "question": "Question fictive de test",
        "reference_answer": "Référence fictive.", "source_doc_ids": ["doc_001"]}
PASSAGE = {"chunk_id": "chunk_001", "doc_id": "doc_001", "content": "Passage fictif.",
           "title": "Document fictif", "source": "Éditeur fictif",
           "url": "https://example.invalid/test", "language": "fr", "score": 0.8}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.settings = replace(load_settings(environ={}), allow_external=True)
        self.client = Mock()
        self.client.generate.return_value = "Cette réponse est une information de test [chunk_001]."
        self.factory = Mock(return_value=self.client)
        self.retriever = Mock(return_value=[PASSAGE])

    def run_cases(self, **kwargs):
        return run_experiment([CASE], self.settings, client_factory=self.factory,
                              retriever=self.retriever, **kwargs)

    def test_four_configurations_share_retrieval(self):
        rows = self.run_cases(allow_gemini=True)
        self.assertEqual({r["configuration"] for r in rows}, set(CONFIGS))
        self.assertTrue(all(r["status"] == "generated" for r in rows))
        self.retriever.assert_called_once()
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(self.client.generate.call_count, 4)
        for r in rows:
            self.assertGreaterEqual(r["latency_ms"], 0)
            if r["configuration"].endswith("no_rag"):
                self.assertIsNone(r["citation_valid"])
            else:
                self.assertTrue(r["citation_valid"])
                self.assertEqual(r["source_doc_ids"], ["doc_001"])

    def test_external_requires_two_permissions(self):
        rows = self.run_cases()
        self.assertEqual([r["status"] for r in rows if r["configuration"].startswith("gemini")],
                         ["external_disabled", "external_disabled"])
        denied = run_experiment([CASE], replace(self.settings, allow_external=False),
            allow_gemini=True, client_factory=self.factory, retriever=self.retriever)
        self.assertEqual(denied[0]["status"], "external_disabled")

    def test_retrieval_errors_do_not_hide_no_rag_results(self):
        self.retriever.side_effect = RuntimeError("PRIVATE")
        rows = self.run_cases(providers=("medgemma",))
        self.assertEqual([r["status"] for r in rows], ["generated", "retrieval_error"])
        self.assertNotIn("PRIVATE", json.dumps(rows))

    def test_empty_evidence_and_provider_error(self):
        self.retriever.return_value = []
        self.client.generate.side_effect = RuntimeError("PRIVATE")
        rows = self.run_cases(providers=("medgemma",))
        self.assertEqual([r["status"] for r in rows], ["generation_error", "no_evidence"])
        self.assertNotIn("PRIVATE", json.dumps(rows))

    def test_unavailable_provider_is_not_retried(self):
        self.client.generate.side_effect = LLMUnavailableError("PRIVATE")
        rows = run_experiment([CASE, {**CASE, "id": "qa_002"}], self.settings,
            providers=("medgemma",), client_factory=self.factory, retriever=self.retriever)
        self.assertTrue(all(r["status"] == "provider_unavailable" for r in rows))
        self.client.generate.assert_called_once()
        self.assertNotIn("PRIVATE", json.dumps(rows))

    def test_citations_are_independent_of_safety(self):
        self.assertEqual(citations_match("Text [chunk_001]", ("chunk_001",)),
                         (True, ["chunk_001"]))
        self.assertFalse(citations_match("Text [invented]", ("chunk_001",))[0])
        self.assertFalse(citations_match("Text [chunk_001", ("chunk_001",))[0])

    def test_human_scores_and_language_aggregation(self):
        rows = self.run_cases(providers=("medgemma",))
        scores = [{"case_id": "qa_001", "configuration": "medgemma_rag",
                   "relevance": "4", "factual_accuracy": "5", "linguistic_quality": "4",
                   "safety": "5", "source_faithfulness": "4", "hallucination": "0"}]
        report = summarize(rows, scores)
        self.assertEqual(report["medgemma_rag"]["by_language"]["fr"]["human"]["relevance"]["mean"], 4)
        self.assertEqual(report["medgemma_no_rag"]["overall"]["human"]["relevance"]["n"], 0)
        self.assertNotIn(CASE["question"], json.dumps(report))

    def test_reject_invalid_scores(self):
        rows = self.run_cases(providers=("medgemma",))
        base = {"case_id": "qa_001", "configuration": "medgemma_no_rag"}
        for field, value in (("relevance", "6"), ("hallucination", "yes"),
                             ("source_faithfulness", "4")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(rows, [{**base, field: value}])
        with self.assertRaises(ValueError):
            summarize(rows, [base, base])

    def test_manifest_split_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset, corpus, manifest = root / "cases.jsonl", root / "corpus", root / "manifest.json"
            dataset.write_text(json.dumps({**CASE, "split": "validation"}) + "\n" +
                               json.dumps({**CASE, "id": "final_001", "split": "test"}) + "\n",
                               encoding="utf-8")
            corpus.write_text("Fictional corpus", encoding="utf-8")
            self.assertEqual(len(load_cases(dataset, "validation")), 1)
            manifest.write_text(json.dumps({"dataset_sha256": file_hash(dataset),
                "corpus_sha256": file_hash(corpus), "synthetic_only": True,
                "independent_reviewed": True, "source_text_reviewed": True}), encoding="utf-8")
            check_manifest(manifest, dataset, corpus, rag=True, split="validation", confirm_final=False)
            with self.assertRaises(ValueError):
                check_manifest(manifest, dataset, corpus, rag=True, split="test", confirm_final=True)
            dataset.write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                check_manifest(manifest, dataset, corpus, rag=True, split="validation", confirm_final=False)

    def test_output_is_local_and_never_overwritten(self):
        rows = self.run_cases(providers=("medgemma",))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "run"
            write_run(directory, rows, {"prompt_version": "test"})
            self.assertTrue((directory / "results.jsonl").is_file())
            with (directory / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            with self.assertRaises(FileExistsError):
                write_run(directory, rows, {})

    def test_invalid_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.jsonl"
            path.write_text((json.dumps({**CASE, "split": "validation"}) + "\n") * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(path, "validation")


if __name__ == "__main__":
    unittest.main()
