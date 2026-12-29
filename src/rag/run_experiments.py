"""Compare retrieval on validation, calibrate abstention, then evaluate the winner once.

Run from the repository root: python -m src.rag.run_experiments
The generated corpus, indexes and reports remain local / DVC artifacts.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from src.rag.chunking import load_corpus
from src.rag.embeddings import EmbeddingModel
from src.rag.evaluate_rag import (
    CONFIG_COLUMNS, METHODS, run_configuration, summarize, calibrate_abstention,
)
from src.rag.vectorstore import ROOT, VECTORSTORE_PATH, get_corpus_version

CORPUS = ROOT / "data/processed/medical_corpus.jsonl"
EVALUATION = ROOT / "data/evaluation/retrieval_test.jsonl"
REPORT_DIR = VECTORSTORE_PATH / "evaluation"
SELECTED_CONFIG = VECTORSTORE_PATH / "selected_rag.json"
MODELS = ("intfloat/multilingual-e5-small", "BAAI/bge-m3")
CHUNK_CONFIGS = (
    (256, 32, "fixed"),
    (400, 40, "fixed"),
)
TOP_KS = (3, 5, 10)
LANGUAGES = {"fr", "en", "ar"}
METRICS = ("precision", "recall", "mrr", "ndcg", "latency_ms", "no_source_rate")


def normalize_queries(rows, corpus_ids):
    """Accept both the CONTRACT schema and the data team's actual JSONL schema."""
    normalized = []
    seen = set()
    for row in rows:
        query_id = row.get("query_id", row.get("id"))
        ids = row.get("relevant_doc_ids", row.get("expected_doc_ids"))
        question = row.get("question")
        split = row.get("split")
        language = row.get("language")
        if not isinstance(query_id, str) or not query_id.strip() or query_id in seen:
            raise ValueError(f"Missing or duplicate query identifier: {query_id!r}")
        if "query_id" in row and "id" in row and row["query_id"] != row["id"]:
            raise ValueError(f"{query_id}: conflicting identifier fields")
        if "relevant_doc_ids" in row and "expected_doc_ids" in row and row["relevant_doc_ids"] != row["expected_doc_ids"]:
            raise ValueError(f"{query_id}: conflicting relevance fields")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{query_id}: empty question")
        if language not in LANGUAGES or split not in {"validation", "test"}:
            raise ValueError(f"{query_id}: invalid split or language")
        if not isinstance(ids, list) or any(not isinstance(i, str) or not i.strip() for i in ids):
            raise ValueError(f"{query_id}: invalid relevant document IDs")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{query_id}: duplicate relevant document IDs")
        missing = set(ids) - corpus_ids
        if missing:
            raise ValueError(f"{query_id}: unknown corpus IDs {sorted(missing)}")
        if "has_answer" in row and (type(row["has_answer"]) is not bool or row["has_answer"] != bool(ids)):
            raise ValueError(f"{query_id}: has_answer inconsistent with relevant IDs")
        seen.add(query_id)
        normalized.append({"query_id": query_id, "question": question,
                           "language": language, "split": split,
                           "relevant_doc_ids": ids})
    for split in ("validation", "test"):
        subset = [q for q in normalized if q["split"] == split]
        if not any(q["relevant_doc_ids"] for q in subset):
            raise ValueError(f"{split}: answerable questions required")
        if not any(not q["relevant_doc_ids"] for q in subset):
            raise ValueError(f"{split}: explicit out-of-scope questions required")
    return normalized


def validate_corpus(documents):
    if not documents:
        raise ValueError("Empty corpus; generate the real data team's corpus first.")
    seen = set()
    for d in documents:
        fields = ("doc_id", "title", "language", "content", "source", "url")
        if any(not isinstance(d.get(k), str) or not d[k].strip() for k in fields):
            raise ValueError(f"Incomplete document metadata: {d.get('doc_id')}")
        if d["doc_id"] in seen:
            raise ValueError(f"Duplicate doc_id: {d['doc_id']}")
        url = urlsplit(d["url"])
        if (d["language"] not in LANGUAGES or d["source"].strip().casefold() == "mock"
                or url.scheme not in {"http", "https"} or not url.hostname
                or url.username is not None or url.password is not None):
            raise ValueError(f"Invalid corpus metadata: {d['doc_id']}")
        seen.add(d["doc_id"])
    return seen


def apply_threshold(results, threshold):
    """Replicate batch abstention without rerunning validation retrieval."""
    gated = results.copy()
    confidence = pd.to_numeric(gated["confidence"], errors="coerce")
    accepted = confidence.notna() & (confidence >= threshold)
    answerable = gated["answerable"].astype(bool)
    for metric in ("precision", "recall", "mrr", "ndcg"):
        gated.loc[answerable & ~accepted, metric] = 0.0
    gated.loc[~answerable & ~accepted, "no_source_rate"] = 1.0
    gated["min_evidence"] = float(threshold)
    return gated


def select_configuration(validation_results):
    """Calibrate each configuration on validation; rank without reading test metrics."""
    frames, candidates = [], []
    for key, group in validation_results.groupby(CONFIG_COLUMNS, sort=True):
        conf = dict(zip(CONFIG_COLUMNS, key))
        threshold = calibrate_abstention(group)
        if threshold is None or not math.isfinite(threshold):
            continue
        gated = apply_threshold(group, threshold)
        frames.append(gated)
        report = summarize(gated)
        row = report[report["language"] == "all"].iloc[0]
        # Give answerable relevance and out-of-scope abstention equal weight.
        objective = (float(row["ndcg"]) + float(row["no_source_rate"])) / 2
        if not math.isfinite(objective):
            continue
        candidates.append({**conf, **{m: float(row[m]) for m in METRICS},
                           "min_evidence": float(threshold), "selection_score": objective})
    if not candidates:
        raise RuntimeError("No valid calibrated configuration. Review validation labels/results; do not invent a threshold.")
    ranking = pd.DataFrame(candidates).sort_values(
        ["selection_score", "ndcg", "recall", "mrr", "precision", "top_k", "latency_ms",
         "model_name", "chunk_size", "overlap", "strategy", "method"],
        ascending=[False, False, False, False, False, True, True, True, True, True, True, True]
    ).reset_index(drop=True)
    return ranking, pd.concat(frames, ignore_index=True)


def code_revision():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip())
        return rev, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def model_revision(embedding):
    # Hugging Face may expose the resolved snapshot commit; do not invent one.
    try:
        revision = getattr(embedding.model[0].auto_model.config, "_commit_hash", None)
        if revision:
            return str(revision)
    except (AttributeError, IndexError, TypeError, KeyError):
        pass
    return "unavailable"


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def log_runs(raw_summary, validation_report, ranking, test_report, versions, selected_path):
    """Log aggregate metrics only (no raw questions or passage text)."""
    import mlflow
    tracking = VECTORSTORE_PATH / "mlflow_rag"
    tracking.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(tracking / 'tracking.db').as_posix()}")
    name = "ChatBotHealthCare-RAG"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(tracking / "runs").as_uri())
    mlflow.set_experiment(name)
    thresholds = {
        tuple(row[c] for c in CONFIG_COLUMNS): float(row["min_evidence"])
        for _, row in ranking.iterrows()
    }
    objectives = {
        tuple(row[c] for c in CONFIG_COLUMNS): float(row["selection_score"])
        for _, row in ranking.iterrows()
    }
    for split, report in (("validation_raw", raw_summary), ("validation", validation_report), ("test", test_report)):
        for key, group in report.groupby(CONFIG_COLUMNS):
            config = dict(zip(CONFIG_COLUMNS, key))
            threshold = "not_applied" if split == "validation_raw" else thresholds.get(key, "not_calibrated")
            model_name = str(config["model_name"])
            with mlflow.start_run(run_name=f"{split}-{model_name.split('/')[-1]}-{config['method']}-{config['chunk_size']}-k{config['top_k']}"):
                mlflow.log_params({**config, "split": split,
                    "corpus_version": versions["corpus_version"],
                    "evaluation_version": versions["evaluation_version"],
                    "git_revision": versions["git_revision"],
                    "git_dirty": versions["git_dirty"],
                    "model_revision": versions["models"][model_name]["revision"],
                    "dimension": versions["models"][model_name]["dimension"],
                    "device": versions["device"],
                    "embedding_batch_size": versions["batch_size"],
                    "configuration_grid_seconds": versions["validation_grid_seconds"],
                    "min_evidence": threshold})
                if split == "validation" and key in objectives:
                    mlflow.log_metric("selection_score", objectives[key])
                for _, row in group.iterrows():
                    vals = {f"{row['language']}_{m}": float(row[m]) for m in METRICS
                            if pd.notna(row[m]) and math.isfinite(float(row[m]))}
                    mlflow.log_metrics(vals)
                if split == "test":
                    mlflow.log_artifact(str(REPORT_DIR / "test_summary.csv"))
                    mlflow.log_artifact(str(selected_path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="cpu or cuda; default: auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    documents = load_corpus(CORPUS)
    corpus_ids = validate_corpus(documents)
    questions = normalize_queries(load_corpus(EVALUATION), corpus_ids)
    validation = [q for q in questions if q["split"] == "validation"]
    test = [q for q in questions if q["split"] == "test"]
    print("Corpus:", len(documents), dict(Counter(d["language"] for d in documents)))
    print("Queries:", len(validation), "validation /", len(test), "test")
    for split, rows in (("validation", validation), ("test", test)):
        print(split, dict(Counter(q["language"] for q in rows)),
              "out_of_scope:", sum(not q["relevant_doc_ids"] for q in rows))
    revision, dirty = code_revision()
    versions = {"corpus_version": get_corpus_version(CORPUS),
                "evaluation_version": get_corpus_version(EVALUATION),
                "git_revision": revision, "git_dirty": dirty, "device": args.device or "auto",
                "batch_size": args.batch_size, "models": {},
                "documents": len(documents), "languages": dict(Counter(d["language"] for d in documents)),
                "validation_queries": len(validation), "test_queries": len(test)}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    start = time.perf_counter()
    for model_name in MODELS:
        embedding = EmbeddingModel(model_name, batch_size=args.batch_size, device=args.device)
        versions["models"][model_name] = {"revision": model_revision(embedding),
            "dimension": int(embedding.dimension)}
        for size, overlap, strategy in CHUNK_CONFIGS:
            print(f"\n--- {model_name} / {size} / {overlap} / {strategy} ---", flush=True)
            frames.append(run_configuration(CORPUS, validation, embedding,
                chunk_size=size, overlap=overlap, strategy=strategy,
                methods=METHODS, top_ks=TOP_KS))
        del embedding
        gc.collect()
    versions["validation_grid_seconds"] = time.perf_counter() - start
    raw_validation = pd.concat(frames, ignore_index=True)
    ranking, calibrated_validation = select_configuration(raw_validation)
    raw_summary = summarize(raw_validation)
    validation_report = summarize(calibrated_validation)
    raw_summary.to_csv(REPORT_DIR / "validation_raw_summary.csv", index=False)
    validation_report.to_csv(REPORT_DIR / "validation_summary.csv", index=False)
    ranking.to_csv(REPORT_DIR / "validation_ranking.csv", index=False)
    best = ranking.iloc[0]
    selected = {"model_name": str(best["model_name"]), "method": str(best["method"]),
        "chunk_size": int(best["chunk_size"]), "overlap": int(best["overlap"]),
        "strategy": str(best["strategy"]), "top_k": int(best["top_k"]),
        "min_evidence": float(best["min_evidence"]),
        "corpus_version": versions["corpus_version"],
        "evaluation_version": versions["evaluation_version"],
        "model_revision": versions["models"][str(best["model_name"])]["revision"]}
    print("\nSelected on validation:", selected, flush=True)
    # Freeze the winner before the held-out test; never rank by test results.
    embedding = EmbeddingModel(selected["model_name"], batch_size=args.batch_size, device=args.device)
    resolved = model_revision(embedding)
    if resolved != "unavailable" and selected["model_revision"] != "unavailable" and resolved != selected["model_revision"]:
        raise RuntimeError("Embedding revision changed during the experiment")
    start = time.perf_counter()
    final_results = run_configuration(CORPUS, test, embedding,
        chunk_size=selected["chunk_size"], overlap=selected["overlap"], strategy=selected["strategy"],
        methods=[selected["method"]], top_ks=[selected["top_k"]], min_evidence=selected["min_evidence"])
    versions["test_seconds"] = time.perf_counter() - start
    test_report = summarize(final_results)
    test_report.to_csv(REPORT_DIR / "test_summary.csv", index=False)
    write_json(REPORT_DIR / "run_metadata.json", versions)
    # Save candidate separately, publish runtime config only after logging and consistency checks.
    candidate_path = REPORT_DIR / "selected_rag.json"
    write_json(candidate_path, selected)
    log_runs(raw_summary, validation_report, ranking, test_report, versions, candidate_path)
    if get_corpus_version(CORPUS) != selected["corpus_version"] or get_corpus_version(EVALUATION) != selected["evaluation_version"]:
        raise RuntimeError("Dataset changed during evaluation; rerun before publishing.")
    write_json(SELECTED_CONFIG, selected)
    print("\nTEST (held out):")
    print(test_report.to_string(index=False))
    print("\nReady:", SELECTED_CONFIG)
    print("Reports:", REPORT_DIR)


if __name__ == "__main__":
    main()
