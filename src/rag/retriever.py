"""Lexical, semantic and hybrid retrieval; stable public RAG interface."""
import json
import math
from functools import lru_cache

from src.rag.chunking import DEFAULT_MODEL, load_corpus, chunk_corpus
from src.rag.embeddings import EmbeddingModel
from src.rag.lexical_search import LexicalRetriever
from src.rag.vectorstore import VectorStore, get_corpus_version, ROOT, VECTORSTORE_PATH


class SemanticRetriever:
    def __init__(self, vectorstore, min_similarity=None, language_bonus=0.02):
        self.embedding_model = vectorstore.embedding_model
        self.collection = vectorstore.load_index()
        self.min_similarity = min_similarity
        self.language_bonus = language_bonus
        self.count = self.collection.count()

    def search(self, query, language, top_k=5):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Empty query")
        if language not in {"fr", "en", "ar"}:
            raise ValueError("Unsupported language")
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Invalid top_k")
        if self.count == 0:
            return []
        query_embedding = self.embedding_model.encode_query(query)
        response = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k * 3, self.count),
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for chunk_id, content, metadata, distance in zip(
            response["ids"][0], response["documents"][0],
            response["metadatas"][0], response["distances"][0]
        ):
            similarity = 1.0 - float(distance)
            if not math.isfinite(similarity):
                raise RuntimeError("Invalid similarity score")
            if self.min_similarity is not None and similarity < self.min_similarity:
                continue
            score = similarity + (self.language_bonus if metadata["language"] == language else 0.0)
            results.append({
                "chunk_id": chunk_id, "doc_id": metadata["doc_id"], "content": content,
                "title": metadata["title"], "source": metadata["source"], "url": metadata["url"],
                "language": metadata["language"], "similarity": similarity, "score": score,
            })
        results.sort(key=lambda result: result["score"], reverse=True)
        return results[:top_k]


def load_semantic_retriever(
    model_name=DEFAULT_MODEL,
    corpus_path=ROOT / "data/processed/medical_corpus.jsonl",
    persist_path=VECTORSTORE_PATH,
    chunk_size=400,
    overlap=40,
    strategy="fixed",
    min_similarity=None,
    language_bonus=0.02,
):
    model = EmbeddingModel(model_name=model_name)
    store = VectorStore(embedding_model=model, corpus_version=get_corpus_version(corpus_path),
                        chunk_size=chunk_size, overlap=overlap, strategy=strategy,
                        persist_path=persist_path)
    return SemanticRetriever(store, min_similarity=min_similarity, language_bonus=language_bonus)


class HybridRetriever:
    def __init__(self, semantic_retriever, lexical_retriever, rrf_k=60,
                 candidate_multiplier=3, semantic_weight=1.0, lexical_weight=1.0):
        self.semantic_retriever = semantic_retriever
        self.lexical_retriever = lexical_retriever
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier
        self.semantic_weight = semantic_weight
        self.lexical_weight = lexical_weight

    def search(self, query, language, top_k=5):
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Invalid top_k")
        candidate_k = top_k * self.candidate_multiplier
        semantic_results = self.semantic_retriever.search(query=query, language=language, top_k=candidate_k)
        lexical_results = self.lexical_retriever.search(query=query, language=language, top_k=candidate_k)
        fused_results = {}
        for results, weight in ((semantic_results, self.semantic_weight), (lexical_results, self.lexical_weight)):
            for rank, result in enumerate(results, start=1):
                chunk_id = result["chunk_id"]
                if chunk_id not in fused_results:
                    fused_results[chunk_id] = {**result, "score": 0.0}
                fused_results[chunk_id]["score"] += weight / (self.rrf_k + rank)
        ranked = sorted(fused_results.values(), key=lambda r: (-r["score"], r["language"] != language, r["chunk_id"]))
        return ranked[:top_k]


def load_hybrid_retriever(
    model_name=DEFAULT_MODEL,
    corpus_path=ROOT / "data/processed/medical_corpus.jsonl",
    persist_path=VECTORSTORE_PATH,
    chunk_size=400,
    overlap=40,
    strategy="fixed",
    lexical_method="bm25",
    min_similarity=None,
):
    semantic = load_semantic_retriever(model_name=model_name, corpus_path=corpus_path,
        persist_path=persist_path, chunk_size=chunk_size, overlap=overlap, strategy=strategy,
        min_similarity=min_similarity)
    chunks = []
    for offset in range(0, semantic.count, 1000):
        records = semantic.collection.get(include=["documents", "metadatas"], limit=1000, offset=offset)
        for chunk_id, content, metadata in zip(records["ids"], records["documents"], records["metadatas"]):
            chunks.append({**metadata, "chunk_id": chunk_id, "content": content})
    return HybridRetriever(semantic, LexicalRetriever(chunks=chunks, method=lexical_method))


SELECTED_CONFIG = VECTORSTORE_PATH / "selected_rag.json"


@lru_cache(maxsize=1)
def _load_selected_retriever():
    if not SELECTED_CONFIG.exists():
        raise RuntimeError("RAG configuration is not available yet; run python -m src.rag.run_experiments")
    with SELECTED_CONFIG.open("r", encoding="utf-8") as file:
        config = json.load(file)
    threshold = config.get("min_evidence")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise RuntimeError("RAG threshold is not calibrated")
    if type(config.get("top_k")) is not int or config["top_k"] <= 0:
        raise RuntimeError("Invalid calibrated top_k")
    corpus_path = ROOT / "data/processed/medical_corpus.jsonl"
    if get_corpus_version(corpus_path) != config["corpus_version"]:
        raise RuntimeError("Corpus version has changed")
    method = config["method"]
    parameters = {
        "model_name": config["model_name"], "corpus_path": corpus_path,
        "chunk_size": config["chunk_size"], "overlap": config["overlap"], "strategy": config["strategy"],
    }
    if method == "semantic":
        retriever = load_semantic_retriever(**parameters)
    elif method in {"hybrid_tfidf", "hybrid_bm25"}:
        retriever = load_hybrid_retriever(**parameters, lexical_method=method.removeprefix("hybrid_"))
    elif method in {"tfidf", "bm25"}:
        chunks = chunk_corpus(load_corpus(corpus_path), model_name=config["model_name"],
            chunk_size=config["chunk_size"], overlap=config["overlap"], strategy=config["strategy"])
        retriever = LexicalRetriever(chunks, method=method)
    else:
        raise ValueError("Unsupported retrieval method")
    return retriever, config


def retrieve(query: str, language: str, top_k: int = 5) -> list[dict]:
    """Return up to top_k passages (also capped at calibrated k).

    Relevance gate: maximum evidence in the RETURNED batch. For requests
    smaller than calibrated k, use the same ranking and check the shorter
    batch conservatively. Never relax the threshold or silently use a mock.
    Individual ranking scores are not probabilities of medical reliability.
    An empty list denotes insufficient evidence; infrastructure errors raise.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Invalid query")
    if language not in {"fr", "en", "ar"}:
        raise ValueError("Unsupported language")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Invalid top_k")
    retriever, config = _load_selected_retriever()
    method = config["method"]
    results = retriever.search(query=query, language=language, top_k=config["top_k"])[:top_k]
    evidence_field = "score" if method in {"tfidf", "bm25"} else "similarity"
    evidence = [float(r[evidence_field]) for r in results if r.get(evidence_field) is not None]
    if any(not math.isfinite(s) for s in evidence):
        raise RuntimeError("Invalid evidence score")
    if not evidence or max(evidence) < config["min_evidence"]:
        return []
    fields = ("chunk_id", "doc_id", "content", "title", "source", "url", "language", "score")
    clean = []
    for result in results:
        if result["source"].strip().casefold() == "mock":
            raise RuntimeError("Mock source detected")
        if not math.isfinite(float(result["score"])):
            raise RuntimeError("Invalid ranking score")
        clean.append({**{field: result[field] for field in fields}, "score": float(result["score"])})
    return clean
