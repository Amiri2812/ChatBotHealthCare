import math
from src.rag.lexical_search import LexicalRetriever
from src.rag.chunking import DEFAULT_MODEL
from src.rag.embeddings import EmbeddingModel
import json
from functools import lru_cache
from src.rag.chunking import load_corpus, chunk_corpus
from src.rag.vectorstore import (
    VectorStore,
    get_corpus_version,
    ROOT,
    VECTORSTORE_PATH
)


class SemanticRetriever:

    def __init__(
        self,
        vectorstore,
        min_similarity=None,
        language_bonus=0.02
    ):

        self.embedding_model = vectorstore.embedding_model
        self.collection = vectorstore.load_index()

        self.min_similarity = min_similarity
        self.language_bonus = language_bonus
        self.count = self.collection.count()

    def search(self, query, language, top_k=5):

        if not query.strip():
            raise ValueError("Empty query")

        if language not in {"fr", "en", "ar"}:
            raise ValueError("Unsupported language")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("Invalid top_k")

        if self.count == 0:
            return []

        query_embedding = (
            self.embedding_model.encode_query(query)
        )

        candidate_k = min(
            top_k * 3,
            self.count
        )

        response = self.collection.query(
            query_embeddings=[
                query_embedding.tolist()
            ],
            n_results=candidate_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        results = []

        for chunk_id, content, metadata, distance in zip(
            response["ids"][0],
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0]
        ):

            similarity = 1.0 - float(distance)

            if not math.isfinite(similarity):
                raise RuntimeError("Invalid similarity score")

            if (
                self.min_similarity is not None
                and similarity < self.min_similarity
            ):
                continue

            score = similarity

            if metadata["language"] == language:
                score += self.language_bonus

            results.append({
                "chunk_id": chunk_id,
                "doc_id": metadata["doc_id"],
                "content": content,
                "title": metadata["title"],
                "source": metadata["source"],
                "url": metadata["url"],
                "language": metadata["language"],
                "similarity": similarity,
                "score": score
            })

        results.sort(
            key=lambda result: result["score"],
            reverse=True
        )

        return results[:top_k]


def load_semantic_retriever(
    model_name=DEFAULT_MODEL,
    corpus_path=ROOT / "data/processed/medical_corpus.jsonl",
    persist_path=VECTORSTORE_PATH,
    chunk_size=400,
    overlap=40,
    strategy="fixed",
    min_similarity=None,
    language_bonus=0.02
):

    corpus_version = get_corpus_version(corpus_path)

    embedding_model = EmbeddingModel(
        model_name=model_name
    )

    vectorstore = VectorStore(
        embedding_model=embedding_model,
        corpus_version=corpus_version,
        chunk_size=chunk_size,
        overlap=overlap,
        strategy=strategy,
        persist_path=persist_path
    )

    return SemanticRetriever(
        vectorstore=vectorstore,
        min_similarity=min_similarity,
        language_bonus=language_bonus
    )

class HybridRetriever:

    def __init__(
        self,
        semantic_retriever,
        lexical_retriever,
        rrf_k=60,
        candidate_multiplier=3,
        semantic_weight=1.0,
        lexical_weight=1.0
    ):

        self.semantic_retriever = semantic_retriever
        self.lexical_retriever = lexical_retriever

        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

        self.semantic_weight = semantic_weight
        self.lexical_weight = lexical_weight

    def search(self, query, language, top_k=5):

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("Invalid top_k")

        candidate_k = top_k * self.candidate_multiplier

        semantic_results = self.semantic_retriever.search(
            query=query,
            language=language,
            top_k=candidate_k
        )

        lexical_results = self.lexical_retriever.search(
            query=query,
            language=language,
            top_k=candidate_k
        )

        fused_results = {}

        rankings = [
            (semantic_results, self.semantic_weight),
            (lexical_results, self.lexical_weight)
        ]

        for results, weight in rankings:

            for rank, result in enumerate(results, start=1):

                chunk_id = result["chunk_id"]

                if chunk_id not in fused_results:

                    fused_results[chunk_id] = {
                        **result,
                        "score": 0.0
                    }

                fused_results[chunk_id]["score"] += (
                    weight / (self.rrf_k + rank)
                )

        ranked_results = sorted(
            fused_results.values(),
            key=lambda result: (
                -result["score"],
                result["language"] != language,
                result["chunk_id"]
            )
        )

        return ranked_results[:top_k]


def load_hybrid_retriever(
    model_name=DEFAULT_MODEL,
    corpus_path=ROOT / "data/processed/medical_corpus.jsonl",
    persist_path=VECTORSTORE_PATH,
    chunk_size=400,
    overlap=40,
    strategy="fixed",
    lexical_method="bm25",
    min_similarity=None
):

    semantic_retriever = load_semantic_retriever(
        model_name=model_name,
        corpus_path=corpus_path,
        persist_path=persist_path,
        chunk_size=chunk_size,
        overlap=overlap,
        strategy=strategy,
        min_similarity=min_similarity
    )

    chunks = []

    batch_size = 1000

    for offset in range(
        0,
        semantic_retriever.count,
        batch_size
    ):

        records = semantic_retriever.collection.get(
            include=["documents", "metadatas"],
            limit=batch_size,
            offset=offset
        )

        for chunk_id, content, metadata in zip(
            records["ids"],
            records["documents"],
            records["metadatas"]
        ):

            chunks.append({
                **metadata,
                "chunk_id": chunk_id,
                "content": content
            })

    lexical_retriever = LexicalRetriever(
        chunks=chunks,
        method=lexical_method
    )

    return HybridRetriever(
        semantic_retriever=semantic_retriever,
        lexical_retriever=lexical_retriever
    )    

SELECTED_CONFIG = (
    VECTORSTORE_PATH / "selected_rag.json"
)


@lru_cache(maxsize=1)
def _load_selected_retriever():

    if not SELECTED_CONFIG.exists():

        raise RuntimeError(
            "RAG configuration is not available yet"
        )

    with SELECTED_CONFIG.open("r", encoding="utf-8") as file:

        config = json.load(file)

    threshold = config.get("min_evidence")

    if threshold is None or not math.isfinite(threshold):
        raise RuntimeError("RAG threshold is not calibrated")

    corpus_path = ROOT / "data/processed/medical_corpus.jsonl"

    if get_corpus_version(corpus_path) != config["corpus_version"]:
        raise RuntimeError("Corpus version has changed")

    method = config["method"]

    parameters = {
        "model_name": config["model_name"],
        "corpus_path": corpus_path,
        "chunk_size": config["chunk_size"],
        "overlap": config["overlap"],
        "strategy": config["strategy"]
    }

    if method == "semantic":

        retriever = load_semantic_retriever(**parameters)

    elif method.startswith("hybrid_"):

        retriever = load_hybrid_retriever(
            **parameters,
            lexical_method=method.removeprefix("hybrid_")
        )

    elif method in {"tfidf", "bm25"}:

        documents = load_corpus(corpus_path)

        chunks = chunk_corpus(
            documents,
            model_name=config["model_name"],
            chunk_size=config["chunk_size"],
            overlap=config["overlap"],
            strategy=config["strategy"]
        )

        retriever = LexicalRetriever(
            chunks,
            method=method
        )

    else:

        raise ValueError("Unsupported retrieval method")

    return retriever, config


def retrieve(
    query: str,
    language: str,
    top_k: int = 5
) -> list[dict]:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Invalid query")

    if language not in {"fr", "en", "ar"}:
        raise ValueError("Unsupported language")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("Invalid top_k")

    retriever, config = _load_selected_retriever()

    method = config["method"]

    results = retriever.search(
        query=query,
        language=language,
        top_k=config["top_k"]
    )[:top_k]

    if method in {"tfidf", "bm25"}:

        evidence = [
            result["score"]
            for result in results
        ]

    else:

        evidence = [
            result["similarity"]
            for result in results
            if result.get("similarity") is not None
        ]

    if not evidence or max(evidence) < config["min_evidence"]:
        return []

    required_fields = [
        "chunk_id",
        "doc_id",
        "content",
        "title",
        "source",
        "url",
        "language",
        "score"
    ]

    if any(result["source"] == "MOCK" for result in results):
        raise RuntimeError("Mock source detected")

    return [
        {
            field: result[field]
            for field in required_fields
        }
        for result in results
    ]