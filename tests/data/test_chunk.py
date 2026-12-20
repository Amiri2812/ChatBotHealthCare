import json
from src.data.chunk import chunk_words, run_chunking


def test_chunk_words_short_text_single_chunk():
    text = " ".join(f"w{i}" for i in range(50))
    assert len(chunk_words(text, chunk_size=400, overlap=80)) == 1


def test_chunk_words_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_words(text, chunk_size=40, overlap=10)
    assert len(chunks) == 3
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_run_chunking_preserves_metadata(tmp_path):
    inp = tmp_path / "cleaned.jsonl"
    out = tmp_path / "chunks.jsonl"
    doc = {
        "doc_id": "who_diabetes_fr",
        "title": "Diabète",
        "language": "fr",
        "source": "OMS",
        "url": "https://www.who.int/fr/news-room/fact-sheets/detail/diabetes",
        "category": "endocrinologie",
        "updated_at": None,
        "retrieved_at": "2026-12-19",
        "content": " ".join(f"mot{i}" for i in range(900)),
    }
    inp.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")
    chunks = run_chunking(inp, out, chunk_size=400, overlap=80)
    assert len(chunks) >= 3
    assert chunks[0]["chunk_id"] == "who_diabetes_fr__chunk_000"
    assert all(c["total_chunks"] == len(chunks) for c in chunks)