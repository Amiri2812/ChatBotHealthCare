"""Clean and deduplicate extracted multilingual medical documents (FR/EN/AR).

Input:  data/processed/extracted_documents.jsonl
Output: data/processed/cleaned_documents.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "data/processed/extracted_documents.jsonl"
OUTPUT_PATH = ROOT / "data/processed/cleaned_documents.jsonl"

LANGUAGES = {"fr", "en", "ar"}

# Caractères de contrôle invisibles (on garde \n et \t).
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Tirets de coupure de mot en fin de ligne (ex: PDF).
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
# Diacritiques arabes (tashkeel) et tatweel pour la clé de déduplication uniquement.
_AR_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
# Codes de brochure internes du CDC (ex: CS247815-B MLS310914-French)
_CDC_CODE_RE = re.compile(r"^CS\d+-[A-Z]\s+MLS\d+-(French|Arabic|English)\s*$", re.MULTILINE)


def normalize_text(text: str) -> str:
    """Normalize Unicode (NFC), whitespace and line breaks while keeping medical meaning."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(line for line in lines if line)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    text = _CDC_CODE_RE.sub("", text)
    return text.strip()


def dedup_key(language: str, text: str) -> str:
    """Build a stable deduplication hash within a language."""
    norm = normalize_text(text).lower()
    if language == "ar":
        norm = _AR_DIACRITICS_RE.sub("", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(f"{language}|{norm}".encode("utf-8")).hexdigest()


def clean_record(record: dict) -> dict | None:
    """Clean one extracted document record; return None if unusable."""
    if not isinstance(record, dict):
        return None
    lang = record.get("language")
    if lang not in LANGUAGES:
        return None
    content = normalize_text(record.get("content", ""))
    if len(content) < 40:
        return None
    title = normalize_text(record.get("title", "")) or record.get("doc_id", "")
    return {
        **record,
        "title": title,
        "content": content,
        "char_count": len(content),
        "word_count": len(content.split()),
    }


def run_cleaning(input_path: Path | str = INPUT_PATH, output_path: Path | str = OUTPUT_PATH) -> list[dict]:
    """Read extracted JSONL, clean, deduplicate per language, and write cleaned JSONL."""
    inp = Path(input_path)
    out = Path(output_path)
    if not inp.is_file():
        raise FileNotFoundError(f"Input not found: {inp}")

    with inp.open("r", encoding="utf-8") as f:
        raw_records = [json.loads(line) for line in f if line.strip()]

    cleaned: list[dict] = []
    seen_hashes: set[str] = set()
    dropped_short = 0
    dropped_dups = 0

    for rec in raw_records:
        c = clean_record(rec)
        if c is None:
            dropped_short += 1
            continue
        key = dedup_key(c["language"], c["content"])
        if key in seen_hashes:
            dropped_dups += 1
            continue
        seen_hashes.add(key)
        cleaned.append(c)

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cleaned)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(out)

    counts = {lang: sum(r["language"] == lang for r in cleaned) for lang in sorted(LANGUAGES)}
    print(f"Input: {len(raw_records)} | Kept: {len(cleaned)} | Dropped short/invalid: {dropped_short} | Duplicates: {dropped_dups}")
    print(f"By language: {counts}")
    print(f"Output: {out}")
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and deduplicate extracted medical documents.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    run_cleaning(args.input, args.output)


if __name__ == "__main__":
    main()