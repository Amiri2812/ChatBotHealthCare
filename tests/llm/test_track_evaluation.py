"""Offline tests for allowlisted MLflow tracking. No server or MLflow needed."""
from copy import deepcopy
import json
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import os
import subprocess
import sys

from src.llm.evaluate_llm import SCORE_FIELDS, summarize
from src.llm.track_evaluation import build_payload, publish, tracking_uri


def metadata():
    return {"split": "validation", "created_utc": "2026-12-25T10:00:00+00:00",
            "dataset_sha256": "a" * 64, "corpus_sha256": "b" * 64,
            "selected_rag_sha256": "c" * 64, "git_revision": "d" * 40,
            "prompt_version": "medical-rag-v1", "no_rag_prompt_version": "medical-no-rag-v1",
            "gemini_model": "gemini-test", "medgemma_model": "google/medgemma-test",
            "medgemma_backend": "ollama", "embedding_model_setting": "intfloat/test",
            "temperature": 0.2, "max_output_tokens": 512, "top_k": 5,
            "max_context_characters": 12000, "question": "PRIVATE QUESTION"}


def summary():
    records = [{"case_id": "private_id", "configuration": "gemini_rag", "language": "fr",
                "status": "generated", "latency_ms": 12.0, "citation_valid": True,
                "language_match": True, "answer": "PRIVATE ANSWER"}]
    return summarize(records, [])


class TrackingTests(unittest.TestCase):
    def test_allowlist_and_rag_metadata(self):
        s = summary()
        s["gemini_rag"]["overall"]["extra"] = "PRIVATE ANSWER"
        payload = build_payload(metadata(), s, {"gemini": "revision-123"})
        p = payload["gemini_rag"]
        self.assertEqual(p["params"]["provider"], "gemini")
        self.assertEqual(p["params"]["model_version"], "revision-123")
        self.assertEqual(p["params"]["rag"], "true")
        self.assertEqual(p["params"]["corpus_sha256"], "b" * 64)
        self.assertEqual(p["metrics"]["fr.status_generated"], 1)
        self.assertEqual(p["metrics"]["overall.mean_generation_latency_ms"], 12)
        self.assertNotIn("PRIVATE", json.dumps(payload))
        self.assertNotIn("private_id", json.dumps(payload))

    def test_no_rag_excludes_corpus_and_marks_unknown_version(self):
        s = summary()
        s["gemini_no_rag"] = s.pop("gemini_rag")
        p = build_payload(metadata(), s)["gemini_no_rag"]["params"]
        self.assertEqual(p["prompt_version"], "medical-no-rag-v1")
        self.assertEqual(p["model_version"], "unresolved")
        self.assertNotIn("corpus_sha256", p)

    def test_reject_invalid_metadata_and_metrics(self):
        for field, value in (("dataset_sha256", "secret"), ("gemini_model", "https://secret"),
                             ("temperature", float("nan")), ("created_utc", "2026-12-25")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_payload({**metadata(), field: value}, summary())
        s = summary()
        s["gemini_rag"]["overall"]["statuses"]["PRIVATE"] = 1
        with self.assertRaises(ValueError):
            build_payload(metadata(), s)

    def test_remote_requires_opt_in(self):
        self.assertEqual(tracking_uri("http://127.0.0.1:5001"), "http://127.0.0.1:5001")
        with self.assertRaises(ValueError):
            tracking_uri("https://example.com")
        self.assertEqual(tracking_uri("https://example.com", allow_remote=True), "https://example.com")
        with self.assertRaises(ValueError):
            tracking_uri("https://user:password@example.com", allow_remote=True)

    def test_publish_and_deduplicate(self):
        payload = build_payload(metadata(), summary())
        client = Mock()
        client.get_experiment_by_name.return_value = None
        client.create_experiment.return_value = "1"
        client.search_runs.return_value = []
        client.create_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="run1"))
        self.assertEqual(publish(payload, client, "test"), {"gemini_rag": "logged"})
        client.set_terminated.assert_called_with("run1", status="FINISHED")
        client.reset_mock()
        client.search_runs.return_value = [SimpleNamespace(info=SimpleNamespace(status="FINISHED"))]
        self.assertEqual(publish(payload, client, "test"), {"gemini_rag": "already_logged"})
        client.create_run.assert_not_called()

        @unittest.skipUnless(importlib.util.find_spec("mlflow"), "MLflow not installed")
        def test_local_sqlite_roundtrip(self):
            with tempfile.TemporaryDirectory() as temp:
                code = """
    import sys
    from pathlib import Path
    from mlflow.tracking import MlflowClient
    from src.llm.track_evaluation import build_payload, publish
    from tests.llm.test_track_evaluation import metadata, summary

    root = Path(sys.argv[1]).resolve()
    client = MlflowClient(tracking_uri="sqlite:///" + (root / "tracking.db").as_posix())
    client.create_experiment("test-local", artifact_location=(root / "artifacts").as_uri())
    payload = build_payload(metadata(), summary())
    assert publish(payload, client, "test-local")["gemini_rag"] == "logged"
    assert publish(payload, client, "test-local")["gemini_rag"] == "already_logged"
    exp = client.get_experiment_by_name("test-local")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.params["provider"] == "gemini"
    assert runs[0].data.metrics["overall.cases"] == 1.0
    """
                result = subprocess.run(
                    [sys.executable, "-c", code, temp],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_logging_marks_run_failed(self):
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="1")
        client.search_runs.return_value = []
        client.create_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="run1"))
        client.log_metric.side_effect = RuntimeError("PRIVATE")
        with self.assertRaises(RuntimeError):
            publish(build_payload(metadata(), summary()), client, "test")
        client.set_terminated.assert_called_with("run1", status="FAILED")


if __name__ == "__main__":
    unittest.main()
