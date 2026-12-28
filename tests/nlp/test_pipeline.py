from pathlib import Path

import pytest

from src.nlp import pipeline


class FakeClassifier:
    def __init__(self):
        self.seen = []

    def predict_one(self, text):
        self.seen.append(text)
        return {"intent": "SYMPTOMS", "confidence": 0.9}


@pytest.fixture()
def fake(monkeypatch):
    clf = FakeClassifier()
    monkeypatch.setattr(pipeline, "_classifier", clf)
    return clf


def check_entities(text, entities):
    for e in entities:
        assert text[e["start"]:e["end"]] == e["text"]


def test_result_keys_and_types(fake):
    r = pipeline.analyze_text("Quels sont les symptômes de l'asthme ?")
    for key in ("original_text", "normalized_text", "language", "intent",
                "intent_confidence", "confidence", "entities"):
        assert key in r
    assert r["language"] == "fr" and 0 <= r["intent_confidence"] <= 1
    assert r["intent_confidence"] == r["confidence"]


def test_original_text_is_intact_and_ner_uses_original(fake):
    text = "  J'ai de la FIÈVRE\net de la toux  "
    r = pipeline.analyze_text(text)
    assert r["original_text"] == text
    assert r["normalized_text"] == "j'ai de la fièvre et de la toux"
    assert fake.seen == [r["normalized_text"]]  # classifier gets preprocessed text
    check_entities(text, r["entities"])
    assert any(e["text"] == "FIÈVRE" for e in r["entities"])


def test_arabic_and_english(fake):
    assert pipeline.analyze_text("ما هي أعراض السكري؟")["language"] == "ar"
    assert pipeline.analyze_text("What are the symptoms of asthma?")["language"] == "en"


@pytest.mark.parametrize("bad", ["", "   ", None, 12, "\u200b\u200b"])
def test_empty_or_invalid_input(fake, bad):
    with pytest.raises(ValueError):
        pipeline.analyze_text(bad)


def test_unknown_language_falls_back_with_warning(fake, monkeypatch):
    monkeypatch.setattr("src.nlp.language_detection._lingua_detect", lambda t: "unknown")
    r = pipeline.analyze_text("xyzzy qwerty")
    assert r["language"] == pipeline.DEFAULT_LANGUAGE
    assert r["language_confident"] is False and "language_unknown" in r["warnings"]


def test_missing_intent_model_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "_classifier", None)
    monkeypatch.setattr(pipeline, "INTENT_MODEL_PATH", tmp_path / "absent.joblib")
    with pytest.raises(pipeline.IntentModelUnavailableError):
        pipeline.analyze_text("Bonjour")


def test_missing_ner_lexicon_degrades_with_warning(fake, monkeypatch):
    def boom(text):
        raise pipeline.MedicalNERUnavailableError("no lexicon")
    monkeypatch.setattr(pipeline, "extract_entities", boom)
    r = pipeline.analyze_text("I have a fever")
    assert r["entities"] == [] and "ner_unavailable" in r["warnings"]


REAL_MODEL = Path(pipeline.INTENT_MODEL_PATH)


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="train the intent model first")
def test_real_model_passes_backend_contract(monkeypatch):
    from src.chatbot.nlp_adapter import analyze_question

    monkeypatch.setattr(pipeline, "_classifier", None)
    for text in ["Bonjour", "I have a fever, can I take ibuprofen?",
                 "ما هي أعراض السكري؟", "Quels sont les symptômes de l'asthme ?"]:
        r = analyze_question(text)  # raises NLPContractError if anything is invalid
        assert r["language"] in ("fr", "en", "ar")
        assert r["original_text"] == text
