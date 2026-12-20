"""Export the final RAG corpus (1,032 complete cleaned documents) with the agreed schema.

Input:  data/processed/cleaned_documents.jsonl
Output: data/processed/medical_corpus.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "data/processed/cleaned_documents.jsonl"
OUTPUT_PATH = ROOT / "data/processed/medical_corpus.jsonl"

KEEP_FIELDS = (
    "doc_id",
    "title",
    "language",
    "source",
    "url",
    "category",
    "updated_at",
    "retrieved_at",
    "content",
    "word_count",
)


def export_medical_corpus(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> list[dict]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        rows = [
            {k: r.get(k) for k in KEEP_FIELDS}
            for line in f
            if line.strip()
            for r in [json.loads(line)]
        ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp = output_path.with_suffix(".jsonl.tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(output_path)

    langs = {
        lang: sum(r["language"] == lang for r in rows)
        for lang in sorted({r["language"] for r in rows})
    }
    print(f"Total: {len(rows)} | Langues: {langs}")
    print(f"Champs: {list(KEEP_FIELDS)}")
    print(f"Output: {output_path}")
    return rows


if __name__ == "__main__":
    export_medical_corpus()