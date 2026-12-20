"""Backend boundary for the NLP team interface."""
import math
from typing import Callable


class NLPUnavailableError(RuntimeError):
    """The NLP dependency could not be called."""


class NLPContractError(NLPUnavailableError):
    """The NLP result does not match the shared interface."""


def analyze_question(
    text: str, *, analyzer: Callable[[str], dict] | None = None,
    min_confidence: float = 0.6,
) -> dict:
    """Validate the NLP output and mark uncertain intents as unknown.

    An injected analyzer is intended for tests. The default resolves the
    team's public function only when called.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be non-empty")
    if type(min_confidence) not in (int, float) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")

    if analyzer is None:
        try:
            from src.nlp.pipeline import analyze_text
        except Exception:
            raise NLPUnavailableError("NLP analyze_text is not available") from None
        analyzer = analyze_text
    try:
        result = analyzer(text)
    except Exception:
        raise NLPUnavailableError("NLP analysis failed") from None

    if not isinstance(result, dict):
        raise NLPContractError("Invalid NLP result")
    language = result.get("language")
    intent = result.get("intent")
    confidence = result.get("intent_confidence", result.get("confidence"))
    if language not in ("fr", "en", "ar") or not isinstance(intent, str) or not intent.strip():
        raise NLPContractError("Invalid NLP language or intent")
    if (type(confidence) not in (int, float) or not math.isfinite(confidence)
            or not 0 <= confidence <= 1):
        raise NLPContractError("Invalid NLP confidence")
    if "original_text" in result and result["original_text"] != text:
        raise NLPContractError("NLP original text differs from input")
    normalized = result.get("normalized_text", text)
    if not isinstance(normalized, str) or not normalized.strip():
        raise NLPContractError("Invalid NLP normalized text")
    entities = result.get("entities")
    if not isinstance(entities, list):
        raise NLPContractError("Invalid NLP entities")
    clean_entities = []
    for entity in entities:
        if not isinstance(entity, dict):
            raise NLPContractError("Invalid NLP entity")
        start, end = entity.get("start"), entity.get("end")
        label, value = entity.get("label"), entity.get("text")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
                or not isinstance(label, str) or not label.strip() or value != text[start:end]):
            raise NLPContractError("Invalid NLP entity offsets or label")
        clean_entities.append({"text": value, "label": label, "start": start, "end": end})

    return {
        "original_text": text,
        "normalized_text": normalized,
        "language": language,
        "intent": intent if confidence >= min_confidence else "unknown",
        "intent_confidence": float(confidence),
        "confidence": float(confidence),
        "entities": clean_entities,
    }
