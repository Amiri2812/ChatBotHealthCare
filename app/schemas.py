"""Public API models. Validation errors never include the submitted text."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionRequest(StrictModel):
    remember: bool = False


class SessionResponse(StrictModel):
    session_id: str
    session_token: str
    remember: bool
    expires_in_seconds: int


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    language: Literal["fr", "en", "ar"] | None = None

    @field_validator("message")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Message must be non-empty")
        return value


class SourceReference(StrictModel):
    doc_id: str
    title: str
    source: str
    url: str


class ChatResponse(StrictModel):
    session_id: str
    answer: str
    language: Literal["fr", "en", "ar"]
    intent: str
    sources: list[SourceReference]
    status: Literal["answered", "emergency", "insufficient_evidence", "out_of_scope", "error"]
    model: str | None
    response_time_ms: float = Field(ge=0)


class HistoryMessage(StrictModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(StrictModel):
    session_id: str
    remember: bool
    messages: list[HistoryMessage]


class HealthResponse(StrictModel):
    status: Literal["ok"]


class MetricsResponse(StrictModel):
    requests: int
    by_status: dict[str, int]
    mean_response_time_ms: float
