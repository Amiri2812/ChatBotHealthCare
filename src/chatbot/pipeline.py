"""Orchestrate safety, NLP, retrieval and generation without exposing raw errors."""
from collections import Counter
from collections.abc import Collection
from functools import lru_cache
import re
from threading import Lock
from time import perf_counter
import unicodedata

from src.chatbot.memory import ConversationMemory
from src.chatbot.nlp_adapter import analyze_question
from src.chatbot.rag_adapter import retrieve_evidence
from src.chatbot.response_validator import is_out_of_scope_request, validate_response
from src.chatbot.safety import assess_safety
from src.common.config import Settings, load_settings
from src.common.schemas import ChatResponse
from src.llm.factory import create_llm
from src.llm.prompts import build_prompts

_MESSAGES = {
    "fr": {
        "invalid": "La demande est invalide. Vérifiez le message et la session.",
        "error": "Le service ne peut pas répondre pour le moment. Réessayez plus tard.",
        "evidence": "Je ne dispose pas de sources suffisantes pour répondre. Pouvez-vous préciser votre question ?",
        "scope": "Je peux fournir des informations médicales générales. Je ne peux pas répondre à cette demande. Pour une situation personnelle, consultez un professionnel de santé.",
        "greeting": "Bonjour. Quelle information médicale générale recherchez-vous ?",
    },
    "en": {
        "invalid": "The request is invalid. Check the message and session.",
        "error": "The service cannot respond right now. Please try again later.",
        "evidence": "I do not have enough source information to answer. Could you clarify your question?",
        "scope": "I can provide general medical information. I cannot answer this request. For personal medical advice, consult a healthcare professional.",
        "greeting": "Hello. What general medical information are you looking for?",
    },
    "ar": {
        "invalid": "الطلب غير صالح. تحقق من الرسالة والجلسة.",
        "error": "لا يمكن للخدمة الرد الآن. يرجى المحاولة لاحقًا.",
        "evidence": "لا تتوفر لدي مصادر كافية للإجابة. هل يمكنك توضيح سؤالك؟",
        "scope": "يمكنني تقديم معلومات طبية عامة. لا يمكنني الإجابة عن هذا الطلب. للشؤون الطبية الشخصية، استشر مختصًا صحيًا.",
        "greeting": "مرحبًا. ما المعلومات الطبية العامة التي تبحث عنها؟",
    },
}
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_INTENT = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_FR = re.compile(r"\b(?:je|le|la|les|des|du|de|un|une|est|que|comment|sur|pour|bonjour)\b|[àâçéèêëîïôùûœ]", re.I)
_EN = re.compile(r"\b(?:i|the|a|an|is|are|what|how|about|can|does|hello|information|of|for|cannot|breathe|pain|chest|help|breathing)\b", re.I)
_OUT_OF_SCOPE = {"out_of_scope", "oos", "non_medical", "unrelated",
                 "personalized_diagnosis", "personalized_prescription", "personalized_dosage"}


def guess_language(text: str) -> str:
    """Best-effort language for early replies before the NLP module runs."""
    text = text[:8000]
    if any(c.isalpha() and "ARABIC" in unicodedata.name(c, "") for c in text):
        return "ar"
    return "en" if len(_EN.findall(text)) > len(_FR.findall(text)) else "fr"


class PipelineMetrics:
    """In-process aggregates only. No messages, session IDs or answers."""
    def __init__(self) -> None:
        self._lock = Lock()
        self._counts = Counter()
        self._total_ms = 0.0

    def record(self, status: str, elapsed_ms: float) -> None:
        with self._lock:
            self._counts[status] += 1
            self._total_ms += elapsed_ms

    def snapshot(self) -> dict:
        with self._lock:
            count = sum(self._counts.values())
            return {"requests": count, "by_status": dict(self._counts),
                    "mean_response_time_ms": self._total_ms / count if count else 0.0}


class ConversationPipeline:
    """Dependencies may be injected for offline tests.

    External inference additionally requires an explicit allowlist of reviewed,
    fictional questions. Never populate it with user input.
    """
    def __init__(
        self, settings: Settings | None = None, *, analyzer=None, retriever=None,
        client_factory=create_llm, memory: ConversationMemory | None = None,
        fictional_questions: Collection[str] = (),
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.analyzer = analyzer
        self.retriever = retriever
        self.client_factory = client_factory
        self.memory = memory if memory is not None else ConversationMemory(
            max_messages=self.settings.max_history_messages
        )
        self.fictional_questions = frozenset(fictional_questions)
        self.metrics = PipelineMetrics()
        self._client = None
        self._client_lock = Lock()

    def _get_client(self):
        with self._client_lock:
            if self._client is None:
                self._client = self.client_factory(self.settings)
            return self._client

    def _model_name(self, client) -> str:
        if self.settings.provider == "gemini":
            return self.settings.gemini_model
        local = getattr(client, "backend_settings", None)
        if local is not None and local.backend == "llama_cpp":
            return local.llama_cpp_model
        if local is not None and local.backend == "ollama":
            return local.ollama_model
        return self.settings.medgemma_model

    def generate(self, message: str, session_id: str, *, preferred_language=None) -> ChatResponse:
        start = perf_counter()
        if preferred_language is not None and preferred_language not in ("fr", "en", "ar"):
            raise ValueError("Unsupported language")
        language = preferred_language or (guess_language(message) if isinstance(message, str) else "fr")
        intent = "unknown"
        safe_id = session_id if isinstance(session_id, str) and _SESSION_ID.fullmatch(session_id) else ""

        def finish(status, answer, *, sources=None, model=None):
            elapsed = round((perf_counter() - start) * 1000, 2)
            self.metrics.record(status, elapsed)
            return {"session_id": safe_id, "answer": answer, "language": language,
                    "intent": intent, "sources": sources or [], "status": status,
                    "model": model, "response_time_ms": elapsed}

        if (not safe_id or not isinstance(message, str) or not message.strip()
                or len(message) > 8000):
            return finish("error", _MESSAGES[language]["invalid"])

        try:
            # Screen the original text before any NLP, retrieval or LLM call.
            decision = assess_safety(message, language)
            if decision.action == "emergency":
                intent = "emergency"
                return finish("emergency", decision.message)
            if decision.action == "clarify":
                return finish("insufficient_evidence", decision.message)

            if is_out_of_scope_request(message):
                return finish("out_of_scope", _MESSAGES[language]["scope"])

            nlp = analyze_question(message, analyzer=self.analyzer)
            language = preferred_language or nlp["language"]
            raw_intent = nlp["intent"]
            intent = raw_intent if _INTENT.fullmatch(raw_intent) else "unknown"
            decision = assess_safety(message, language, nlp)
            if decision.action == "emergency":
                return finish("emergency", decision.message)
            if decision.action == "clarify":
                return finish("insufficient_evidence", decision.message)

            if intent.casefold() in _OUT_OF_SCOPE:
                return finish("out_of_scope", _MESSAGES[language]["scope"])
            if intent.casefold() == "greeting":
                return finish("answered", _MESSAGES[language]["greeting"])
            if intent.casefold() == "unknown":
                return finish("insufficient_evidence", _MESSAGES[language]["evidence"])

            passages = retrieve_evidence(message, language, self.settings.top_k,
                max_top_k=self.settings.max_top_k, retriever=self.retriever)
            if not passages:
                return finish("insufficient_evidence", _MESSAGES[language]["evidence"])

            external = self.settings.provider == "gemini"
            if external and (not self.settings.allow_external or message not in self.fictional_questions):
                return finish("error", _MESSAGES[language]["error"])

            history = self.memory.get_for_prompt(safe_id, external_provider=external)
            prompts = build_prompts(message, language, passages, history=history,
                max_context_characters=self.settings.max_context_characters,
                max_history_messages=self.settings.max_history_messages)
            if not prompts.source_ids:
                return finish("insufficient_evidence", _MESSAGES[language]["evidence"])

            client = self._get_client()
            answer = client.generate(system_prompt=prompts.system_prompt, user_prompt=prompts.user_prompt)
            validation = validate_response(answer, prompts.source_ids, language=language)
            if not validation.valid:
                return finish("error", _MESSAGES[language]["error"])

            by_id = {p["chunk_id"]: p for p in passages}
            sources, seen_docs = [], set()
            for chunk_id in validation.cited_ids:
                passage = by_id[chunk_id]
                if passage["doc_id"] not in seen_docs:
                    sources.append({key: passage[key] for key in ("doc_id", "title", "source", "url")})
                    seen_docs.add(passage["doc_id"])

            model = self._model_name(client)
            # External experiments never store conversational history.
            if not external and self.memory.enabled:
                self.memory.append(safe_id, "user", message)
                self.memory.append(safe_id, "assistant", answer)
            return finish("answered", answer.strip(), sources=sources, model=model)
        except Exception:
            # Dependency errors can contain private input or provider credentials.
            return finish("error", _MESSAGES[language]["error"])


@lru_cache(maxsize=1)
def _default_pipeline() -> ConversationPipeline:
    return ConversationPipeline()


def generate_response(message: str, session_id: str) -> dict:
    """Public entry point. Default instances never permit external user queries."""
    try:
        return _default_pipeline().generate(message, session_id)
    except (OSError, ValueError, RuntimeError):
        language = guess_language(message) if isinstance(message, str) else "fr"
        safe_id = session_id if isinstance(session_id, str) and _SESSION_ID.fullmatch(session_id) else ""
        # Urgent guidance remains available even if configuration cannot load.
        if safe_id and isinstance(message, str) and 0 < len(message) <= 8000 and message.strip():
            decision = assess_safety(message, language)
            if decision.action in ("emergency", "clarify"):
                return {"session_id": safe_id, "answer": decision.message, "language": language,
                        "intent": "emergency" if decision.action == "emergency" else "unknown",
                        "sources": [], "status": "emergency" if decision.action == "emergency"
                        else "insufficient_evidence", "model": None, "response_time_ms": 0.0}
        return {"session_id": safe_id, "answer": _MESSAGES[language]["error"], "language": language,
                "intent": "unknown", "sources": [], "status": "error", "model": None,
                "response_time_ms": 0.0}
