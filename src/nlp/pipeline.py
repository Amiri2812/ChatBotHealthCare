"""Final NLP pipeline used by the backend: analyze_text(text) -> dict.

Flow (agreed with Maroua):
  * language   : src.nlp.language_detection (rules, optional Lingua fallback)
  * intent     : IntentClassifier on the PREPROCESSED text
  * entities   : medical NER on the ORIGINAL text, so offsets are valid
Note: the intent classifier alone is not a sufficient safety mechanism for
emergencies; the backend/LLM safety layer must stay in place.
"""
from __future__ import annotations

from pathlib import Path

import joblib

from src.nlp.language_detection import SUPPORTED, detect_language_details
from src.nlp.medical_ner import MedicalNERUnavailableError, extract_entities
from src.nlp.preprocessing import preprocess_text

ROOT = Path(__file__).resolve().parents[2]
INTENT_MODEL_PATH = ROOT / "models" / "intent" / "intent_classifier.joblib"
# The backend only accepts fr / en / ar. Used when the language is unknown.
DEFAULT_LANGUAGE = "fr"

_classifier = None


class IntentModelUnavailableError(RuntimeError):
    """The trained intent model is missing or cannot be loaded."""


def _get_classifier():
    global _classifier
    if _classifier is None:
        try:
            _classifier = joblib.load(INTENT_MODEL_PATH)
        except Exception as exc:
            raise IntentModelUnavailableError(
                f"Cannot load intent model {INTENT_MODEL_PATH}: {exc}"
            ) from exc
    return _classifier


def analyze_text(text: str) -> dict:
    """Analyze one user question.

    Returns original_text, normalized_text, language, intent, intent_confidence,
    confidence (same value, both names are accepted by the backend), entities,
    language_confident and warnings.
    Raises ValueError for empty input and IntentModelUnavailableError when the
    trained model is absent (an intent is never invented).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    normalized = preprocess_text(text)
    if not normalized:
        raise ValueError("text has no usable content")

    warnings: list[str] = []

    details = detect_language_details(text)
    language = details["language"]
    language_confident = language in SUPPORTED
    if not language_confident:
        language = DEFAULT_LANGUAGE
        warnings.append("language_unknown")
    if details.get("mixed"):
        warnings.append("mixed_languages")

    prediction = _get_classifier().predict_one(normalized)

    try:
        entities = extract_entities(text)  # ORIGINAL text: offsets stay valid
    except MedicalNERUnavailableError:
        entities = []
        warnings.append("ner_unavailable")

    return {
        "original_text": text,
        "normalized_text": normalized,
        "language": language,
        "language_confident": language_confident,
        "intent": prediction["intent"],
        "intent_confidence": prediction["confidence"],
        "confidence": prediction["confidence"],
        "entities": entities,
        "warnings": warnings,
    }
