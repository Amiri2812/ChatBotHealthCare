"""Regression tests for the evaluation schema, ranking and public contract."""
import pandas as pd
import pytest

from src.rag import retriever as retrieval
from src.rag.run_experiments import normalize_queries, apply_threshold, select_configuration
from src.rag.evaluate_rag import compute_metrics


def rows():
    return [
        {"id": "v1", "question": "question 1", "language": "en", "split": "validation",
         "expected_doc_ids": ["d1"], "has_answer": True},
        {"id": "v2", "question": "question 2", "language": "en", "split": "validation",
         "expected_doc_ids": [], "has_answer": False},
        {"query_id": "t1", "question": "question 3", "language": "fr", "split": "test",
         "relevant_doc_ids": ["d1"]},
        {"query_id": "t2", "question": "question 4", "language": "ar", "split": "test",
         "relevant_doc_ids": []},
    ]


def test_normalize_current_and_contract_schemas():
    normalized = normalize_queries(rows(), {"d1"})
    assert normalized[0]["query_id"] == "v1"
    assert normalized[0]["relevant_doc_ids"] == ["d1"]
    assert normalized[1]["relevant_doc_ids"] == []
    assert normalized[2]["query_id"] == "t1"


def test_unknown_document_rejected():
    with pytest.raises(ValueError, match="unknown corpus IDs"):
        normalize_queries(rows(), {"other"})


def test_inconsistent_has_answer_rejected():
    data = rows()
    data[0]["has_answer"] = False
    with pytest.raises(ValueError, match="has_answer"):
        normalize_queries(data, {"d1"})


def test_duplicate_query_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        normalize_queries(rows() + [rows()[0]], {"d1"})


def test_document_metrics_not_double_counted():
    result = compute_metrics([{"doc_id": "d1"}, {"doc_id": "d1"}, {"doc_id": "d2"}], ["d1"], 3)
    assert result["precision"] == pytest.approx(1/3)
    assert result["recall"] == 1
    assert result["mrr"] == 1
    assert result["ndcg"] == 1


def sample_validation():
    base = {"model_name": "model", "chunk_size": 400, "overlap": 40,
            "strategy": "fixed", "method": "semantic", "top_k": 5, "language": "en",
            "latency_ms": 1.0}
    return pd.DataFrame([
        {**base, "query_id": "v1", "answerable": True, "confidence": 0.8,
         "precision": .2, "recall": 1., "mrr": 1., "ndcg": 1., "no_source_rate": None},
        {**base, "query_id": "v2", "answerable": False, "confidence": 0.2,
         "precision": None, "recall": None, "mrr": None, "ndcg": None, "no_source_rate": 0.},
    ])


def test_calibration_ranking_uses_validation():
    ranking, gated = select_configuration(sample_validation())
    assert ranking.iloc[0]["selection_score"] == pytest.approx(1)
    assert ranking.iloc[0]["min_evidence"] == pytest.approx(.8)
    assert gated.iloc[1]["no_source_rate"] == 1


def test_abstention_zeroes_answerable_metrics():
    gated = apply_threshold(sample_validation(), .9)
    assert gated.iloc[0]["recall"] == 0
    assert gated.iloc[0]["ndcg"] == 0
    assert gated.iloc[1]["no_source_rate"] == 1


def test_no_calibration_is_not_silently_published():
    data = sample_validation()
    data.loc[0, "recall"] = 0
    with pytest.raises(RuntimeError, match="No valid calibrated"):
        select_configuration(data)


def test_public_batch_threshold_and_cap(monkeypatch):
    class Stub:
        def search(self, query, language, top_k):
            assert top_k == 3
            return [
                {"chunk_id": "c1", "doc_id": "d1", "content": "text", "title": "title",
                 "source": "TEST", "url": "https://example.org/1", "language": "en",
                 "score": .031, "similarity": .3},
                {"chunk_id": "c2", "doc_id": "d2", "content": "text", "title": "title",
                 "source": "TEST", "url": "https://example.org/2", "language": "fr",
                 "score": .03, "similarity": .8},
            ]
    monkeypatch.setattr(retrieval, "_load_selected_retriever",
        lambda: (Stub(), {"method": "hybrid_bm25", "top_k": 3, "min_evidence": .7}))
    assert retrieval.retrieve("question", "fr", 1) == []
    result = retrieval.retrieve("question", "fr", 10)
    assert len(result) == 2
    assert "similarity" not in result[0]
    with pytest.raises(ValueError):
        retrieval.retrieve("question", "fr", True)
