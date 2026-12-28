import pytest

from src.nlp import language_detection as ld
from src.nlp.language_detection import detect_language, detect_language_details


@pytest.mark.parametrize("text,expected", [
    ("J'ai de la fièvre depuis hier.", "fr"),
    ("Quels sont les symptômes du diabète ?", "fr"),
    ("Bonjour", "fr"),
    ("I have had a fever since yesterday.", "en"),
    ("What are the symptoms of diabetes?", "en"),
    ("Hello", "en"),
    ("ما هي أعراض السكري؟", "ar"),
    ("مرحبا", "ar"),
])
def test_basic_languages(text, expected):
    assert detect_language(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "12345", "?!...", "😀"])
def test_no_letters_is_unknown(text):
    assert detect_language(text) == "unknown"


def test_non_string_rejected():
    with pytest.raises(TypeError):
        detect_language(None)


def test_mixed_text_is_flagged_and_uses_dominant_script():
    d = detect_language_details("ما هي أعراض السكري و fever")
    assert d["language"] == "ar" and d["mixed"] is True
    d = detect_language_details("I have a fever and a cough, ما هو العلاج")
    assert d["language"] == "en" and d["mixed"] is True


def test_unknown_when_no_evidence_and_no_lingua(monkeypatch):
    monkeypatch.setattr(ld, "_lingua_detect", lambda text: "unknown")
    assert detect_language("xyzzy qwerty") == "unknown"


def test_lingua_fallback_is_used_when_rules_have_no_evidence(monkeypatch):
    monkeypatch.setattr(ld, "_lingua_detect", lambda text: "fr")
    d = detect_language_details("xyzzy qwerty")
    assert d["language"] == "fr" and d["method"] == "lingua"
