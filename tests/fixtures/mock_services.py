"""Fictional test doubles. Never import from application or production modules."""
import json
from pathlib import Path

_DATA = json.loads(Path(__file__).with_name("shared_contract.json").read_text(encoding="utf-8"))
_QUESTIONS = {
    "Bonjour": ("fr", "greeting"),
    "Hello": ("en", "greeting"),
    "مرحبا": ("ar", "greeting"),
}


def analyze_text(text: str) -> dict:
    """Deterministic fixture lookup; this is not language or intent detection."""
    if not text.strip():
        raise ValueError("text must be non-empty")
    language, intent = _QUESTIONS.get(text, ("fr", "unknown"))
    return {
        "original_text": text,
        "normalized_text": text.lower(),
        "language": language,
        "intent": intent,
        "intent_confidence": 0.9 if text in _QUESTIONS else 0.0,
        "entities": [],
    }


def retrieve(query: str, language: str, top_k: int = 5) -> list[dict]:
    """Return fictional passages only for exact fixture questions."""
    if not query.strip() or language not in {"fr", "en", "ar"}:
        raise ValueError("invalid query or language")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    ids = {
        doc_id
        for item in _DATA["retrieval_queries"]
        if item["question"] == query and item["language"] == language
        for doc_id in item["relevant_doc_ids"]
    }
    return [dict(p) for p in _DATA["passages"] if p["doc_id"] in ids][:top_k]
