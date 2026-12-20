import json
from pathlib import Path

import pytest

from src.nlp.medical_ner import (
    LABELS,
    MedicalNER,
    MedicalNERUnavailableError,
    extract_entities,
)

LEXICON = {
    "DISEASE": ["asthma", "asthme", "السكري", "type 2 diabetes", "diabetes"],
    "SYMPTOM": ["fever", "fièvre", "mal à la tête"],
    "MEDICATION": ["ibuprofen", "paracétamol"],
    "BODY_PART": ["head", "genou", "الركبة"],
}


@pytest.fixture()
def ner():
    return MedicalNER(LEXICON)


def check_contract(text, entities):
    for e in entities:
        assert e["label"] in LABELS
        assert isinstance(e["start"], int) and isinstance(e["end"], int)
        assert 0 <= e["start"] < e["end"] <= len(text)
        assert text[e["start"]:e["end"]] == e["text"]


def test_english(ner):
    text = "Can I take ibuprofen if I have asthma?"
    ents = ner.extract(text)
    check_contract(text, ents)
    assert [(e["text"], e["label"]) for e in ents] == [("ibuprofen", "MEDICATION"), ("asthma", "DISEASE")]


def test_french_accents_and_offsets(ner):
    text = "J'ai de la fièvre et mal à la tête depuis hier."
    ents = ner.extract(text)
    check_contract(text, ents)
    assert (ents[0]["start"], ents[0]["end"]) == (11, 17)
    assert ents[1]["text"] == "mal à la tête"


def test_arabic(ner):
    text = "ما هي أعراض السكري؟"
    ents = ner.extract(text)
    check_contract(text, ents)
    assert ents == [{"text": "السكري", "label": "DISEASE", "start": 12, "end": 18}]


def test_longest_match_wins(ner):
    text = "I have type 2 diabetes."
    ents = ner.extract(text)
    assert [e["text"] for e in ents] == ["type 2 diabetes"]


def test_case_insensitive_keeps_original_text(ner):
    text = "FEVER since yesterday"
    ents = ner.extract(text)
    assert ents[0]["text"] == "FEVER"
    check_contract(text, ents)


def test_no_match_inside_a_longer_word(ner):
    assert ner.extract("The headache is mild.") == []  # 'head' is inside 'headache'


def test_multiple_entities(ner):
    text = "Fever and asthma, take ibuprofen for the head"
    ents = ner.extract(text)
    check_contract(text, ents)
    assert {e["label"] for e in ents} == set(LABELS)


def test_negation_is_still_annotated(ner):
    # the annotation policy annotates negated mentions too
    ents = ner.extract("I do not have asthma.")
    assert [e["text"] for e in ents] == ["asthma"]


@pytest.mark.parametrize("text", ["", "   ", "Bonjour", "What is the weather today?"])
def test_empty_and_out_of_domain(ner, text):
    assert ner.extract(text) == []


def test_non_string_input(ner):
    assert ner.extract(None) == []


def test_empty_lexicon():
    assert MedicalNER({}).extract("fever") == []


def test_unknown_label_rejected():
    with pytest.raises(ValueError):
        MedicalNER({"CONDITION": ["x"]})


def test_missing_lexicon_file(tmp_path):
    with pytest.raises(MedicalNERUnavailableError):
        MedicalNER.from_file(tmp_path / "absent.json")


def test_invalid_lexicon_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(MedicalNERUnavailableError):
        MedicalNER.from_file(bad)


def test_default_lexicon_loads_and_respects_contract():
    text = "Can I take metformin?"
    ents = extract_entities(text)
    check_contract(text, ents)
