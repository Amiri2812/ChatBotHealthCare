"""Ephemeral session capabilities and opt-in conversation memory."""
from dataclasses import dataclass
from hashlib import sha256
import hmac
import secrets
from threading import RLock
from time import monotonic

from src.chatbot.memory import ConversationMemory


@dataclass
class _Session:
    token_hash: bytes
    expires_at: float
    remember: bool


def _digest(token: str) -> bytes:
    return sha256(token.encode("utf-8")).digest()


class SessionCapacityError(RuntimeError):
    pass


class _ConsentMemory(ConversationMemory):
    def __init__(self, store, max_messages: int):
        super().__init__(enabled=True, max_messages=max_messages)
        self.store = store

    def append(self, session_id, role, content):
        with self.store.lock:
            session = self.store._live(session_id)
            if session is None or not session.remember:
                return False
            return super().append(session_id, role, content)

    def get_history(self, session_id):
        with self.store.lock:
            session = self.store._live(session_id)
            if session is None or not session.remember:
                return []
            return super().get_history(session_id)


class SessionStore:
    """Single-process, expiring sessions. Tokens are returned only at creation."""
    def __init__(self, *, ttl_seconds=1800, max_sessions=256, max_messages=6, clock=monotonic):
        if ttl_seconds < 1 or max_sessions < 1:
            raise ValueError("Invalid session limits")
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.clock = clock
        self.lock = RLock()
        self._sessions = {}
        self.memory = _ConsentMemory(self, max_messages)

    def _live(self, session_id):
        session = self._sessions.get(session_id)
        if session is not None and self.clock() >= session.expires_at:
            self._sessions.pop(session_id)
            self.memory.clear(session_id)
            return None
        return session

    def cleanup(self):
        with self.lock:
            for session_id in list(self._sessions):
                self._live(session_id)

    def create(self, remember=False):
        with self.lock:
            self.cleanup()
            if len(self._sessions) >= self.max_sessions:
                raise SessionCapacityError("Session capacity reached")
            session_id = ConversationMemory.new_session_id()
            token = secrets.token_urlsafe(32)
            self._sessions[session_id] = _Session(
                _digest(token), self.clock() + self.ttl_seconds, bool(remember))
            return {"session_id": session_id, "session_token": token, "remember": bool(remember),
                    "expires_in_seconds": self.ttl_seconds}

    def _authorized(self, session_id, token):
        session = self._live(session_id)
        if session is None or not isinstance(token, str) or not token or len(token) > 256:
            return None
        return session if hmac.compare_digest(session.token_hash, _digest(token)) else None

    def authorized(self, session_id, token):
        with self.lock:
            return self._authorized(session_id, token) is not None

    def history(self, session_id, token):
        with self.lock:
            session = self._authorized(session_id, token)
            if session is None:
                return None
            return {"session_id": session_id, "remember": session.remember,
                    "messages": self.memory.get_history(session_id)}

    def clear_history(self, session_id, token):
        with self.lock:
            session = self._authorized(session_id, token)
            if session is None:
                return False
            # Revoking consent also prevents in-flight replies being stored.
            session.remember = False
            self.memory.clear(session_id)
            return True
