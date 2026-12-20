import math
import time
import numpy as np
import pandas as pd

from src.rag.chunking import load_corpus, chunk_corpus

from src.rag.vectorstore import (
    VectorStore,
    get_corpus_version
)

from src.rag.retriever import (
    SemanticRetriever,
    HybridRetriever
)

from src.rag.lexical_search import LexicalRetriever


METHODS = [
    "tfidf",
    "bm25",
    "semantic",
    "hybrid_bm25",
    "hybrid_tfidf"
]

CONFIG_COLUMNS = [
    "model_name",
    "chunk_size",
    "overlap",
    "strategy",
    "method",
    "top_k"
]


def compute_metrics(results, relevant_doc_ids, k):

    relevant = set(relevant_doc_ids)

    if not relevant:
        return {
            "precision": None,
            "recall": None,
            "mrr": None,
            "ndcg": None
        }

    # Deduplicate documents while preserving ranking
    retrieved = list(dict.fromkeys(
        result["doc_id"]
        for result in results[:k]
    ))

    relevance = [
        int(doc_id in relevant)
        for doc_id in retrieved
    ]

    hits = sum(relevance)

    precision = hits / k

    recall = hits / len(relevant)

    mrr = next(
        (1 / rank
         for rank, value in enumerate(relevance, start=1)
         if value == 1),
        0.0
    )

    dcg = sum(
        value / math.log2(rank + 1)
        for rank, value in enumerate(relevance, start=1)
    )

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(
            1, min(len(relevant), k) + 1
        )
    )

    return {
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
        "ndcg": dcg / idcg if idcg else 0.0
    }


def get_evidence_score(results, method):

    if method in {"tfidf", "bm25"}:

        scores = [
            result["score"]
            for result in results
        ]

    else:

        scores = [
            result["similarity"]
            for result in results
            if result.get("similarity") is not None
        ]

    return max(scores, default=None)


def evaluate(
    retriever,
    queries,
    method,
    top_k,
    min_evidence=None
):

    records = []

    for item in queries:

        start = time.perf_counter()

        results = retriever.search(
            query=item["question"],
            language=item["language"],
            top_k=top_k
        )

        evidence = get_evidence_score(results, method)

        if min_evidence is not None:

            if evidence is None or evidence < min_evidence:
                results = []

        latency = (time.perf_counter() - start) * 1000

        metrics = compute_metrics(
            results,
            item["relevant_doc_ids"],
            top_k
        )

        answerable = bool(item["relevant_doc_ids"])

        records.append({
            "query_id": item["query_id"],
            "language": item["language"],
            "answerable": answerable,
            "method": method,
            "top_k": top_k,
            "confidence": evidence,
            **metrics,
            "latency_ms": latency,
            "no_source_rate": (
                None if answerable else float(not results)
            )
        })

    return pd.DataFrame(records)


def run_configuration(
    corpus_path,
    queries,
    embedding_model,
    chunk_size=400,
    overlap=40,
    strategy="fixed",
    methods=METHODS,
    top_ks=(3, 5, 10),
    min_evidence=None
):

    documents = load_corpus(corpus_path)

    chunks = chunk_corpus(
        documents,
        model_name=embedding_model.model_name,
        chunk_size=chunk_size,
        overlap=overlap,
        strategy=strategy
    )

    store = VectorStore(
        embedding_model=embedding_model,
        corpus_version=get_corpus_version(corpus_path),
        chunk_size=chunk_size,
        overlap=overlap,
        strategy=strategy
    )

    store.build_index(chunks)

    semantic = SemanticRetriever(store)

    retrievers = {
        "semantic": semantic
    }

    for method in ["tfidf", "bm25"]:

        if (
            method in methods
            or f"hybrid_{method}" in methods
        ):

            lexical = LexicalRetriever(
                chunks,
                method=method
            )

            retrievers[method] = lexical

            retrievers[f"hybrid_{method}"] = (
                HybridRetriever(semantic, lexical)
            )

    frames = []

    for method in methods:

        for k in top_ks:

            print(
                embedding_model.model_name,
                chunk_size,
                strategy,
                method,
                k
            )

            results = evaluate(
                retriever=retrievers[method],
                queries=queries,
                method=method,
                top_k=k,
                min_evidence=min_evidence
            )

            results["model_name"] = embedding_model.model_name
            results["chunk_size"] = chunk_size
            results["overlap"] = overlap
            results["strategy"] = strategy

            frames.append(results)

    return pd.concat(frames, ignore_index=True)


def summarize(results):

    combined = pd.concat(
        [
            results,
            results.assign(language="all")
        ],
        ignore_index=True
    )

    return combined.groupby(
        CONFIG_COLUMNS + ["language"],
        as_index=False
    ).agg(
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        mrr=("mrr", "mean"),
        ndcg=("ndcg", "mean"),
        latency_ms=("latency_ms", "mean"),
        no_source_rate=("no_source_rate", "mean")
    )


def calibrate_abstention(validation_results):

    # Require explicit queries without relevant sources
    if validation_results["answerable"].all():
        return None

    confidence = pd.to_numeric(
        validation_results["confidence"],
        errors="coerce"
    )

    supported = (
        validation_results["recall"].fillna(0) > 0
    ).to_numpy()

    values = confidence.dropna().unique()

    if not supported.any() or supported.all() or not len(values):
        return None

    thresholds = np.append(
        values,
        np.nextafter(values.max(), np.inf)
    )

    best_threshold = None
    best_score = -1

    for threshold in sorted(thresholds, reverse=True):

        accepted = (
            confidence.notna()
            & (confidence >= threshold)
        ).to_numpy()

        sensitivity = accepted[supported].mean()
        specificity = (~accepted[~supported]).mean()

        balanced_accuracy = (
            sensitivity + specificity
        ) / 2

        if balanced_accuracy > best_score:

            best_score = balanced_accuracy
            best_threshold = float(threshold)

    return best_threshold

def log_rag_experiments(
    results,
    corpus_path,
    evaluation_path,
    split="validation",
    threshold=None
):

    import mlflow
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]

    tracking_dir = root / "artifacts/vectorstore/mlflow_rag"

    tracking_dir.mkdir(parents=True, exist_ok=True)

    database = tracking_dir / "tracking.db"

    mlflow.set_tracking_uri(
        f"sqlite:///{database.as_posix()}"
    )

    experiment_name = "ChatBotHealthCare-RAG"

    if mlflow.get_experiment_by_name(experiment_name) is None:

        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=(tracking_dir / "runs").as_uri()
        )

    mlflow.set_experiment(experiment_name)

    report = summarize(results)

    metric_names = [
        "precision",
        "recall",
        "mrr",
        "ndcg",
        "latency_ms",
        "no_source_rate"
    ]

    for keys, group in report.groupby(CONFIG_COLUMNS):

        configuration = dict(
            zip(CONFIG_COLUMNS, keys)
        )

        run_name = (
            f"{split}-"
            f"{configuration['model_name'].split('/')[-1]}-"
            f"{configuration['method']}-"
            f"{configuration['chunk_size']}-"
            f"k{configuration['top_k']}"
        )

        with mlflow.start_run(run_name=run_name):

            mlflow.log_params(configuration)

            mlflow.log_params({
                "split": split,
                "corpus_version": get_corpus_version(corpus_path),
                "evaluation_version": get_corpus_version(
                    evaluation_path
                ),
                "abstention_threshold": (
                    threshold
                    if threshold is not None
                    else "not_calibrated"
                )
            })

            for _, row in group.iterrows():

                language = row["language"]

                metrics = {
                    f"{language}_{metric}": float(row[metric])
                    for metric in metric_names
                    if pd.notna(row[metric])
                    and math.isfinite(float(row[metric]))
                }

                mlflow.log_metrics(metrics)