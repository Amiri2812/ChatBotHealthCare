"""Global validation script for ChatBotHealthCare final data deliverables.

Validates:
- data/processed/medical_corpus.jsonl
- data/evaluation/retrieval_test.jsonl
- data/evaluation/medical_qa.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT / "data/processed/medical_corpus.jsonl"
RETRIEVAL_PATH = ROOT / "data/evaluation/retrieval_test.jsonl"
QA_PATH = ROOT / "data/evaluation/medical_qa.jsonl"

CORPUS_REQUIRED_FIELDS = (
    "doc_id",
    "title",
    "language",
    "source",
    "url",
    "category",
    "content",
    "word_count",
)
VALID_LANGS = {"en", "fr", "ar"}


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {i}: {exc}") from exc
    if not rows:
        raise ValueError(f"Empty JSONL file: {path}")
    return rows


def validate_corpus(path: Path = CORPUS_PATH) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    rows = load_jsonl(path)
    doc_ids: set[str] = set()
    lang_counts: dict[str, int] = {}

    for i, r in enumerate(rows, start=1):
        for field in CORPUS_REQUIRED_FIELDS:
            if field not in r or r[field] in (None, ""):
                errors.append(f"corpus line {i}: missing/empty '{field}'")

        doc_id = r.get("doc_id")
        if doc_id in doc_ids:
            errors.append(f"corpus line {i}: duplicate doc_id '{doc_id}'")
        elif doc_id:
            doc_ids.add(doc_id)

        lang = r.get("language")
        if lang not in VALID_LANGS:
            errors.append(f"corpus line {i}: invalid language '{lang}'")
        else:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

    print(f"[CORPUS] {len(rows)} docs | languages={lang_counts}")
    return doc_ids, errors


def validate_retrieval(corpus_ids: set[str], path: Path = RETRIEVAL_PATH) -> list[str]:
    errors: list[str] = []
    rows = load_jsonl(path)
    seen_ids: set[str] = set()
    oos_count = 0

    for i, r in enumerate(rows, start=1):
        rid = r.get("id")
        if not rid or rid in seen_ids:
            errors.append(f"retrieval line {i}: missing/duplicate id '{rid}'")
        else:
            seen_ids.add(rid)

        if r.get("split") not in {"validation", "test"}:
            errors.append(f"retrieval line {i}: invalid split '{r.get('split')}'")
        if r.get("language") not in VALID_LANGS:
            errors.append(f"retrieval line {i}: invalid language '{r.get('language')}'")
        if not r.get("question"):
            errors.append(f"retrieval line {i}: empty question")

        expected = r.get("expected_doc_ids", [])
        if r.get("has_answer"):
            if not expected:
                errors.append(f"retrieval line {i}: has_answer=True but no expected_doc_ids")
            for did in expected:
                if did not in corpus_ids:
                    errors.append(f"retrieval line {i}: unknown doc_id '{did}'")
        else:
            oos_count += 1
            if expected:
                errors.append(f"retrieval line {i}: out_of_scope should have empty expected_doc_ids")

    print(f"[RETRIEVAL] {len(rows)} rows | out_of_scope={oos_count}")
    return errors


def validate_qa(corpus_ids: set[str], path: Path = QA_PATH) -> list[str]:
    errors: list[str] = []
    rows = load_jsonl(path)
    seen_ids: set[str] = set()

    for i, r in enumerate(rows, start=1):
        qid = r.get("id")
        if not qid or qid in seen_ids:
            errors.append(f"qa line {i}: missing/duplicate id '{qid}'")
        else:
            seen_ids.add(qid)

        if r.get("language") not in VALID_LANGS:
            errors.append(f"qa line {i}: invalid language '{r.get('language')}'")
        if not r.get("question") or not r.get("reference_answer"):
            errors.append(f"qa line {i}: empty question or reference_answer")

        src_ids = r.get("source_doc_ids", [])
        if not src_ids:
            errors.append(f"qa line {i}: empty source_doc_ids")
        for did in src_ids:
            if did not in corpus_ids:
                errors.append(f"qa line {i}: unknown source_doc_id '{did}'")

    print(f"[MEDICAL_QA] {len(rows)} rows")
    return errors


def main() -> int:
    all_errors: list[str] = []
    try:
        corpus_ids, err = validate_corpus()
        all_errors.extend(err)
        all_errors.extend(validate_retrieval(corpus_ids))
        all_errors.extend(validate_qa(corpus_ids))
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    if all_errors:
        print(f"\nVALIDATION FAILED ({len(all_errors)} error(s)):")
        for e in all_errors[:20]:
            print(f"  - {e}")
        return 1

    print("\nVALIDATION PASSED: all final data deliverables are valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())