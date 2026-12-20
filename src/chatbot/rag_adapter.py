"""Validate the RAG team's public retrieval interface at the backend boundary."""
import math
from numbers import Real
import re
from typing import Callable
from urllib.parse import urlsplit


class RAGUnavailableError(RuntimeError):
    """The retriever or its index could not be used."""


class RAGContractError(RAGUnavailableError):
    """The retriever returned an invalid result."""


def _valid_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        _ = parsed.port
        return (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                and parsed.username is None and parsed.password is None)
    except ValueError:
        return False


def retrieve_evidence(
    query: str, language: str, top_k: int = 5, *, max_top_k: int = 10,
    retriever: Callable[..., list[dict]] | None = None,
) -> list[dict]:
    """Return validated passages, [] for no evidence, or raise on failure.

    The retriever owns relevance calibration. Scores are ranking signals
    and are never interpreted here as medical confidence.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be non-empty")
    if language not in ("fr", "en", "ar"):
        raise ValueError("Unsupported language")
    if type(max_top_k) is not int or max_top_k < 1:
        raise ValueError("max_top_k must be positive")
    if type(top_k) is not int or not 1 <= top_k <= max_top_k:
        raise ValueError("top_k must be within the configured limit")

    if retriever is None:
        try:
            from src.rag.retriever import retrieve
        except Exception:
            raise RAGUnavailableError("RAG retriever is not available") from None
        retriever = retrieve
    try:
        results = retriever(query=query, language=language, top_k=top_k)
    except Exception:
        raise RAGUnavailableError("RAG retrieval failed") from None

    if not isinstance(results, list) or len(results) > top_k:
        raise RAGContractError("Invalid RAG result list")
    clean = []
    seen = set()
    fields = ("chunk_id", "doc_id", "content", "title", "source", "url", "language")
    for result in results:
        if not isinstance(result, dict) or any(
            not isinstance(result.get(key), str) or not result[key].strip() for key in fields
        ):
            raise RAGContractError("Missing RAG passage metadata")
        if (not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", result["chunk_id"])
                or result["chunk_id"] in seen or result["language"] not in ("fr", "en", "ar")
                or result["source"].strip().casefold() == "mock"
                or not _valid_url(result["url"])):
            raise RAGContractError("Invalid RAG passage metadata")
        score = result.get("score")
        if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(score):
            raise RAGContractError("Invalid RAG score")
        seen.add(result["chunk_id"])
        clean.append({**{key: result[key] for key in fields}, "score": float(score)})
    return clean
