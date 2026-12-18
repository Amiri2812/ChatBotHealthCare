"""Shared interface types for ChatBotHealthCare.

These types describe the agreed corpus/retrieval contract and proposed
backend/NLP interfaces. Runtime validation belongs at module boundaries.
"""
from typing import Literal, NotRequired, TypedDict

Language = Literal["fr", "en", "ar"]
ChatStatus = Literal[
    "answered", "emergency", "insufficient_evidence", "out_of_scope", "error"
]


class MedicalDocument(TypedDict):
    doc_id: str
    title: str
    language: Language
    content: str
    source: str
    url: str
    category: str
    updated_at: str | None
    retrieved_at: str


class RetrievalQuery(TypedDict):
    query_id: str
    question: str
    language: Language
    relevant_doc_ids: list[str]
    split: Literal["validation", "test"]


class RetrievedPassage(TypedDict):
    chunk_id: str
    doc_id: str
    content: str
    title: str
    source: str
    url: str
    language: Language
    score: float


class Entity(TypedDict):
    text: str
    label: str
    start: int
    end: int


class NLPAnalysis(TypedDict):
    language: Language
    intent: str
    intent_confidence: float
    entities: list[Entity]
    original_text: NotRequired[str]
    normalized_text: NotRequired[str]


class ChatRequest(TypedDict):
    message: str
    session_id: str
    language: NotRequired[Language]


class SourceReference(TypedDict):
    doc_id: str
    title: str
    source: str
    url: str


class ChatResponse(TypedDict):
    session_id: str
    answer: str
    language: Language
    intent: str
    sources: list[SourceReference]
    status: ChatStatus
    model: str | None
    response_time_ms: float
