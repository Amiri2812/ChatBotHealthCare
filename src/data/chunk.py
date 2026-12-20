"""Chunk cleaned multilingual medical documents for RAG ingestion.

Input:  data/processed/cleaned_documents.jsonl
Output: data/processed/rag_chunks.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "data/processed/cleaned_documents.jsonl"
OUTPUT_PATH = ROOT / "data/processed/rag_chunks.jsonl"


def chunk_words(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping word-based chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)] if words else []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def run_chunking(
    input_path: Path | str = INPUT_PATH,
    output_path: Path | str = OUTPUT_PATH,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[dict]:
    """Read cleaned documents, split into chunks, and write rag_chunks.jsonl."""
    inp = Path(input_path)
    out = Path(output_path)
    if not inp.is_file():
        raise FileNotFoundError(f"Input not found: {inp}")

    with inp.open("r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]

    records: list[dict] = []
    for doc in docs:
        pieces = chunk_words(doc["content"], chunk_size=chunk_size, overlap=overlap)
        total = len(pieces)
        for idx, piece in enumerate(pieces):
            records.append(
                {
                    "chunk_id": f"{doc['doc_id']}__chunk_{idx:03d}",
                    "doc_id": doc["doc_id"],
                    "chunk_index": idx,
                    "total_chunks": total,
                    "title": doc["title"],
                    "language": doc["language"],
                    "source": doc["source"],
                    "url": doc["url"],
                    "category": doc["category"],
                    "updated_at": doc.get("updated_at"),
                    "retrieved_at": doc["retrieved_at"],
                    "word_count": len(piece.split()),
                    "content": piece,
                }
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(out)

    counts = {
        lang: sum(r["language"] == lang for r in records)
        for lang in sorted({r["language"] for r in records})
    }
    print(f"Documents: {len(docs)} -> Chunks: {len(records)} (size={chunk_size}, overlap={overlap})")
    print(f"Chunks by language: {counts}")
    print(f"Output: {out}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk cleaned documents for RAG.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=80)
    args = parser.parse_args()
    run_chunking(args.input, args.output, args.chunk_size, args.overlap)


if __name__ == "__main__":
    main()