import json
from src.data.clean import clean_record, dedup_key, normalize_text, run_cleaning


def test_normalize_preserves_medical_negation_and_units():
    raw = "Le patient ne doit pas prendre  500 mg\r\n\r\n\r\nde paracétamol."
    out = normalize_text(raw)
    assert "ne doit pas" in out
    assert "500 mg" in out
    assert "\r" not in out


def test_clean_record_drops_short_or_bad_language():
    assert clean_record({"doc_id": "1", "language": "es", "content": "x" * 100}) is None
    assert clean_record({"doc_id": "2", "language": "fr", "content": "trop court"}) is None


def test_dedup_key_arabic_ignores_diacritics():
    assert dedup_key("ar", "السُّكَّرِي") == dedup_key("ar", "السكري")


def test_run_cleaning_deduplicates_within_language(tmp_path):
    inp = tmp_path / "extracted.jsonl"
    out = tmp_path / "cleaned.jsonl"
    text = "Ceci est un texte médical suffisamment long pour être conservé dans le corpus."
    rows = [
        {"doc_id": "d1", "language": "fr", "title": "T1", "content": text},
        {"doc_id": "d2", "language": "fr", "title": "T2", "content": text},
        {"doc_id": "d3", "language": "en", "title": "T3", "content": text},
    ]
    inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cleaned = run_cleaning(inp, out)
    assert len(cleaned) == 2
    assert {r["doc_id"] for r in cleaned} == {"d1", "d3"}