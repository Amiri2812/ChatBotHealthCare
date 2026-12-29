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
from src.chatbot.response_validator import (
    is_out_of_scope_request,
    validate_response,
)
from src.chatbot.safety import assess_safety
from src.common.config import Settings, load_settings
from src.common.schemas import ChatResponse
from src.llm.factory import create_llm
from src.llm.prompts import build_prompts


_MESSAGES = {
    "fr": {
        "invalid": (
            "La demande est invalide. Vérifiez le message et la session."
        ),
        "error": (
            "Le service ne peut pas répondre pour le moment. "
            "Réessayez plus tard."
        ),
        "evidence": (
            "Je ne dispose pas de sources suffisantes pour répondre. "
            "Pouvez-vous préciser votre question ?"
        ),
        "scope": (
            "Je peux fournir des informations médicales générales. "
            "Je ne peux pas répondre à cette demande. "
            "Pour une situation personnelle, consultez un professionnel de santé."
        ),
        "greeting": (
            "Bonjour. Quelle information médicale générale recherchez-vous ?"
        ),
    },

    "en": {
        "invalid": (
            "The request is invalid. Check the message and session."
        ),
        "error": (
            "The service cannot respond right now. Please try again later."
        ),
        "evidence": (
            "I do not have enough source information to answer. "
            "Could you clarify your question?"
        ),
        "scope": (
            "I can provide general medical information. "
            "I cannot answer this request. "
            "For personal medical advice, consult a healthcare professional."
        ),
        "greeting": (
            "Hello. What general medical information are you looking for?"
        ),
    },

    "ar": {
        "invalid": (
            "الطلب غير صالح. تحقق من الرسالة والجلسة."
        ),
        "error": (
            "لا يمكن للخدمة الرد الآن. يرجى المحاولة لاحقًا."
        ),
        "evidence": (
            "لا تتوفر لدي مصادر كافية للإجابة. "
            "هل يمكنك توضيح سؤالك؟"
        ),
        "scope": (
            "يمكنني تقديم معلومات طبية عامة. "
            "لا يمكنني الإجابة عن هذا الطلب. "
            "للشؤون الطبية الشخصية، استشر مختصًا صحيًا."
        ),
        "greeting": (
            "مرحبًا. ما المعلومات الطبية العامة التي تبحث عنها؟"
        ),
    },
}


_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")

_INTENT = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")

_FR = re.compile(
    r"\b(?:je|le|la|les|des|du|de|un|une|est|que|comment|"
    r"sur|pour|bonjour)\b|[àâçéèêëîïôùûœ]",
    re.I,
)

_EN = re.compile(
    r"\b(?:i|the|a|an|is|are|what|how|about|can|does|hello|"
    r"information|of|for|cannot|breathe|pain|chest|help|breathing)\b",
    re.I,
)

_OUT_OF_SCOPE = {
    "out_of_scope",
    "oos",
    "non_medical",
    "unrelated",
    "personalized_diagnosis",
    "personalized_prescription",
    "personalized_dosage",
}


def guess_language(text: str) -> str:
    """Estimate the language before NLP processing."""

    text = text[:8000]

    if any(
        char.isalpha()
        and "ARABIC" in unicodedata.name(char, "")
        for char in text
    ):
        return "ar"

    return (
        "en"
        if len(_EN.findall(text)) > len(_FR.findall(text))
        else "fr"
    )


class PipelineMetrics:
    """Thread-safe aggregate metrics without storing user messages."""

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

            return {
                "requests": count,
                "by_status": dict(self._counts),
                "mean_response_time_ms": (
                    self._total_ms / count if count else 0.0
                ),
            }


class ConversationPipeline:
    """Orchestrate NLP, safety, RAG and LLM generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        analyzer=None,
        retriever=None,
        client_factory=create_llm,
        memory: ConversationMemory | None = None,
        fictional_questions: Collection[str] = (),
    ) -> None:

        self.settings = (
            settings if settings is not None else load_settings()
        )

        self.analyzer = analyzer
        self.retriever = retriever
        self.client_factory = client_factory

        self.memory = (
            memory
            if memory is not None
            else ConversationMemory(
                max_messages=self.settings.max_history_messages
            )
        )

        self.fictional_questions = frozenset(fictional_questions)

        self.metrics = PipelineMetrics()

        self._client = None
        self._client_lock = Lock()

    def _get_client(self):
        """Load the LLM client only when required."""

        with self._client_lock:
            if self._client is None:
                self._client = self.client_factory(self.settings)

            return self._client

    def _model_name(self, client) -> str:
        """Return the configured model name."""

        if self.settings.provider == "gemini":
            return self.settings.gemini_model

        local = getattr(client, "backend_settings", None)

        if local is not None and local.backend == "llama_cpp":
            return local.llama_cpp_model

        if local is not None and local.backend == "ollama":
            return local.ollama_model

        return self.settings.medgemma_model

    def generate(
        self,
        message: str,
        session_id: str,
        *,
        preferred_language=None,
    ) -> ChatResponse:

        start = perf_counter()

        if (
            preferred_language is not None
            and preferred_language not in ("fr", "en", "ar")
        ):
            raise ValueError("Unsupported language")

        language = preferred_language or (
            guess_language(message)
            if isinstance(message, str)
            else "fr"
        )

        intent = "unknown"

        safe_id = (
            session_id
            if isinstance(session_id, str)
            and _SESSION_ID.fullmatch(session_id)
            else ""
        )

        def finish(status, answer, *, sources=None, model=None):

            elapsed = round(
                (perf_counter() - start) * 1000,
                2,
            )

            self.metrics.record(status, elapsed)

            return {
                "session_id": safe_id,
                "answer": answer,
                "language": language,
                "intent": intent,
                "sources": sources or [],
                "status": status,
                "model": model,
                "response_time_ms": elapsed,
            }

        # Input validation

        if (
            not safe_id
            or not isinstance(message, str)
            or not message.strip()
            or len(message) > 8000
        ):
            return finish(
                "error",
                _MESSAGES[language]["invalid"],
            )

        try:

            # Safety analysis before NLP processing

            decision = assess_safety(message, language)

            if decision.action == "emergency":
                intent = "emergency"

                return finish(
                    "emergency",
                    decision.message,
                )

            if decision.action == "clarify":
                return finish(
                    "insufficient_evidence",
                    decision.message,
                )

            if is_out_of_scope_request(message):
                return finish(
                    "out_of_scope",
                    _MESSAGES[language]["scope"],
                )

            # NLP analysis

            nlp = analyze_question(
                message,
                analyzer=self.analyzer,
            )

            language = preferred_language or nlp["language"]

            raw_intent = nlp["intent"]

            intent = (
                raw_intent
                if _INTENT.fullmatch(raw_intent)
                else "unknown"
            )

            # Safety analysis after NLP processing

            decision = assess_safety(
                message,
                language,
                nlp,
            )

            if decision.action == "emergency":
                intent = "emergency"

                return finish(
                    "emergency",
                    decision.message,
                )

            if decision.action == "clarify":
                return finish(
                    "insufficient_evidence",
                    decision.message,
                )

            # Intent routing

            if intent.casefold() in _OUT_OF_SCOPE:
                return finish(
                    "out_of_scope",
                    _MESSAGES[language]["scope"],
                )

            if intent.casefold() == "greeting":
                return finish(
                    "answered",
                    _MESSAGES[language]["greeting"],
                )

            # Allow pre-approved Arabic definition questions
            # to proceed to retrieval in demonstration mode.
            # Preserve the original NLP classification.

            if intent.casefold() == "unknown":

                demo_definition = (
                    self.settings.provider == "gemini"
                    and self.settings.allow_external
                    and language == "ar"
                    and nlp["language"] == "ar"
                    and message in self.fictional_questions
                    and message.startswith("ما هو ")
                    and message.endswith("؟")
                )

                if not demo_definition:
                    return finish(
                        "insufficient_evidence",
                        _MESSAGES[language]["evidence"],
                    )

                print(
                    "[DEMO] Arabic definition: "
                    "unknown intent, checking evidence",
                    flush=True,
                )

            # RAG retrieval

            passages = retrieve_evidence(
                message,
                language,
                self.settings.top_k,
                max_top_k=self.settings.max_top_k,
                retriever=self.retriever,
            )

            if not passages:
                return finish(
                    "insufficient_evidence",
                    _MESSAGES[language]["evidence"],
                )

            # External provider authorization

            external = self.settings.provider == "gemini"

            if external:

                if not self.settings.allow_external:
                    print(
                        "[LLM] External calls disabled",
                        flush=True,
                    )

                    return finish(
                        "error",
                        _MESSAGES[language]["error"],
                    )

                if message not in self.fictional_questions:
                    print(
                        "[LLM] Question outside demo list",
                        flush=True,
                    )

                    return finish(
                        "error",
                        _MESSAGES[language]["error"],
                    )

                print(
                    "[LLM] Question authorized",
                    flush=True,
                )

            # Conversation history

            history = self.memory.get_for_prompt(
                safe_id,
                external_provider=external,
            )

            # Reference management

            by_id = {
                passage["chunk_id"]: passage
                for passage in passages
            }

            if len(by_id) != len(passages):
                raise ValueError("Duplicate chunk ID")

            prompt_passages = passages
            aliases = {}

            # Short citation identifiers for Gemini

            if external:

                aliases = {
                    f"S{i}": passage["chunk_id"]
                    for i, passage in enumerate(
                        passages,
                        start=1,
                    )
                }

                prompt_passages = [
                    {
                        **by_id[real_id],
                        "chunk_id": alias,
                    }
                    for alias, real_id in aliases.items()
                ]

            # Prompt construction

            prompts = build_prompts(
                message,
                language,
                prompt_passages,
                history=history,
                max_context_characters=(
                    self.settings.max_context_characters
                ),
                max_history_messages=(
                    self.settings.max_history_messages
                ),
            )

            if not prompts.source_ids:
                return finish(
                    "insufficient_evidence",
                    _MESSAGES[language]["evidence"],
                )

            # LLM generation

            client = self._get_client()

            system = prompts.system_prompt

            if external:

                allowed = " ".join(
                    f"[{key}]"
                    for key in prompts.source_ids
                )

                system += (
                    "\nFor this request the ONLY valid "
                    "citation markers are: "
                    + allowed
                    + ". Use only the markers that support "
                    "each claim. Copy each marker exactly "
                    "in its own brackets. Never cite doc_id, "
                    "titles or examples."
                )

            answer = client.generate(
                system_prompt=system,
                user_prompt=prompts.user_prompt,
            )

                        # Validate generated content and citations

            validation = validate_response(
                answer,
                prompts.source_ids,
                language=language,
            )

            if external:

                real_ids = tuple(
                    aliases[key]
                    for key in prompts.source_ids
                )

                if validation.valid:

                    answer = re.sub(
                        r"\[(S[0-9]+)\]",
                        lambda match: (
                            "[" + aliases[match[1]] + "]"
                        ),
                        answer,
                    )

                    validation = validate_response(
                        answer,
                        real_ids,
                        language=language,
                    )

                elif validation.reason == "unknown_citation":

                    # Support original identifiers when the
                    # response already uses actual chunk IDs.
                    if set(real_ids).isdisjoint(aliases):
                        validation = validate_response(
                            answer,
                            real_ids,
                            language=language,
                        )

            if not validation.valid:

                print(
                    f"[VALIDATION ERROR] {validation.reason}",
                    flush=True,
                )

                return finish(
                    "error",
                    _MESSAGES[language]["error"],
                )
            
            # Extract cited sources and remove duplicates

            sources = []
            seen_docs = set()

            for chunk_id in validation.cited_ids:

                passage = by_id[chunk_id]

                if passage["doc_id"] not in seen_docs:

                    sources.append(
                        {
                            key: passage[key]
                            for key in (
                                "doc_id",
                                "title",
                                "source",
                                "url",
                            )
                        }
                    )

                    seen_docs.add(passage["doc_id"])

            # Model metadata

            model = self._model_name(client)

            # Store history only for local providers

            if not external and self.memory.enabled:

                self.memory.append(
                    safe_id,
                    "user",
                    message,
                )

                self.memory.append(
                    safe_id,
                    "assistant",
                    answer,
                )

            return finish(
                "answered",
                answer.strip(),
                sources=sources,
                model=model,
            )

        except Exception as exc:

            print(
                f"[PIPELINE ERROR] {type(exc).__name__}",
                flush=True,
            )

            return finish(
                "error",
                _MESSAGES[language]["error"],
            )


@lru_cache(maxsize=1)
def _default_pipeline() -> ConversationPipeline:
    """Return the default shared pipeline."""

    return ConversationPipeline()


def generate_response(
    message: str,
    session_id: str,
) -> dict:
    """Public entry point for chatbot generation."""

    try:

        return _default_pipeline().generate(
            message,
            session_id,
        )

    except (OSError, ValueError, RuntimeError):

        language = (
            guess_language(message)
            if isinstance(message, str)
            else "fr"
        )

        safe_id = (
            session_id
            if isinstance(session_id, str)
            and _SESSION_ID.fullmatch(session_id)
            else ""
        )

        if (
            safe_id
            and isinstance(message, str)
            and message.strip()
            and len(message) <= 8000
        ):

            decision = assess_safety(
                message,
                language,
            )

            if decision.action in ("emergency", "clarify"):

                return {
                    "session_id": safe_id,
                    "answer": decision.message,
                    "language": language,
                    "intent": (
                        "emergency"
                        if decision.action == "emergency"
                        else "unknown"
                    ),
                    "sources": [],
                    "status": (
                        "emergency"
                        if decision.action == "emergency"
                        else "insufficient_evidence"
                    ),
                    "model": None,
                    "response_time_ms": 0.0,
                }

        return {
            "session_id": safe_id,
            "answer": _MESSAGES[language]["error"],
            "language": language,
            "intent": "unknown",
            "sources": [],
            "status": "error",
            "model": None,
            "response_time_ms": 0.0,
        }