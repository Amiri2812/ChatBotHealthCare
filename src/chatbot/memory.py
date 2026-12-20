"""Bounded, optional in-process conversation memory.

Storage is disabled by default. Session IDs isolate entries but do not
authenticate callers. The API must authorize access before reading or deleting.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import re
import secrets
from threading import RLock
from time import monotonic
from typing import Callable, Literal

Role = Literal["user", "assistant"]


@dataclass
class _Session:
    updated_at: float
    messages: list[dict[str, str]] = field(default_factory=list, repr=False)


class ConversationMemory:
    def __init__(
        self, *, enabled: bool = False, max_messages: int = 6,
        ttl_seconds: int = 1800, max_sessions: int = 256,
        max_message_characters: int = 2000, clock: Callable[[], float] = monotonic,
    ) -> None:
        if type(enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if type(max_messages) is not int or max_messages < 0:
            raise ValueError("max_messages must be a non-negative integer")
        for name, value in (("ttl_seconds", ttl_seconds),
                            ("max_sessions", max_sessions),
                            ("max_message_characters", max_message_characters)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.enabled = enabled
        self.max_messages = max_messages
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.max_message_characters = max_message_characters
        self._clock = clock
        self._lock = RLock()
        self._sessions: OrderedDict[str, _Session] = OrderedDict()

    @staticmethod
    def new_session_id() -> str:
        """Generate an opaque ID. Authentication is still required at the API."""
        return secrets.token_urlsafe(32)

    @staticmethod
    def _validate_id(session_id: str) -> None:
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
            raise ValueError("Invalid session ID")

    def _expire(self, now: float) -> None:
        for key in list(self._sessions):
            if now - self._sessions[key].updated_at >= self.ttl_seconds:
                del self._sessions[key]

    def append(self, session_id: str, role: Role, content: str) -> bool:
        """Store an opted-in message. Return False if disabled or oversized."""
        self._validate_id(session_id)
        if role not in ("user", "assistant"):
            raise ValueError("Role must be user or assistant")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message must be non-empty")
        if not self.enabled or self.max_messages == 0 or len(content) > self.max_message_characters:
            return False
        with self._lock:
            now = self._clock()
            self._expire(now)
            if session_id not in self._sessions:
                if len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
                self._sessions[session_id] = _Session(updated_at=now)
            session = self._sessions[session_id]
            session.messages.append({"role": role, "content": content})
            session.messages = session.messages[-self.max_messages:]
            session.updated_at = now
            self._sessions.move_to_end(session_id)
        return True

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return copies. Call only after authorizing access to the session."""
        self._validate_id(session_id)
        with self._lock:
            self._expire(self._clock())
            session = self._sessions.get(session_id)
            return [dict(message) for message in session.messages] if session else []

    def get_for_prompt(self, session_id: str, *, external_provider: bool) -> list[dict[str, str]]:
        """Never include stored history in prompts sent to external providers."""
        self._validate_id(session_id)
        if type(external_provider) is not bool:
            raise ValueError("external_provider must be a boolean")
        if external_provider:
            return []
        return self.get_history(session_id)

    def clear(self, session_id: str) -> bool:
        """Remove one session's messages. Call only after authorization."""
        self._validate_id(session_id)
        with self._lock:
            self._expire(self._clock())
            return self._sessions.pop(session_id, None) is not None
