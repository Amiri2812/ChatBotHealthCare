"""Generate enriched retrieval_test.jsonl and medical_qa.jsonl from medical_corpus.jsonl.

Outputs:
- data/evaluation/retrieval_test.jsonl
- data/evaluation/medical_qa.jsonl
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT / "data/processed/medical_corpus.jsonl"
OUT_DIR = ROOT / "data/evaluation"
RETRIEVAL_OUT = OUT_DIR / "retrieval_test.jsonl"
QA_OUT = OUT_DIR / "medical_qa.jsonl"


def load_corpus_by_id(corpus_path: Path = CORPUS_PATH) -> dict[str, dict]:
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as f:
        return {
            r["doc_id"]: r
            for line in f
            if line.strip()
            for r in [json.loads(line)]
        }


def first_sentences(text: str, max_chars: int = 360) -> str:
    """Extract a clean short reference excerpt from a document."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    last_dot = max(cut.rfind("."), cut.rfind("؟"), cut.rfind("?"))
    return (cut[: last_dot + 1] if last_dot > 80 else cut).strip()


# Curated evaluation queries (EN / FR / AR + out_of_scope)
SEED_RETRIEVAL = [
    # --- EN: Core chronic conditions & tests ---
    {
        "id": "ret_en_001",
        "split": "validation",
        "language": "en",
        "question": "What is the A1C blood test used for?",
        "expected_doc_ids": ["medlineplus_6308"],
        "has_answer": True,
        "topic": "diabetes",
    },
    {
        "id": "ret_en_002",
        "split": "test",
        "language": "en",
        "question": "Which test measures average blood sugar levels over the past few months?",
        "expected_doc_ids": ["medlineplus_6308"],
        "has_answer": True,
        "topic": "diabetes",
    },
    {
        "id": "ret_en_003",
        "split": "validation",
        "language": "en",
        "question": "What can cause abdominal pain?",
        "expected_doc_ids": ["medlineplus_3061"],
        "has_answer": True,
        "topic": "digestive",
    },
    {
        "id": "ret_en_004",
        "split": "test",
        "language": "en",
        "question": "Why might someone experience pain in their belly or stomach area?",
        "expected_doc_ids": ["medlineplus_3061"],
        "has_answer": True,
        "topic": "digestive",
    },
    {
        "id": "ret_en_005",
        "split": "test",
        "language": "en",
        "question": "How is asthma managed according to WHO?",
        "expected_doc_ids": ["who_asthma_en"],
        "has_answer": True,
        "topic": "asthma",
    },
    {
        "id": "ret_en_006",
        "split": "validation",
        "language": "en",
        "question": "What causes breathing difficulties and wheezing in people with asthma?",
        "expected_doc_ids": ["who_asthma_en"],
        "has_answer": True,
        "topic": "asthma",
    },
    {
        "id": "ret_en_007",
        "split": "test",
        "language": "en",
        "question": "What are the main facts about hypertension?",
        "expected_doc_ids": ["who_hypertension_en"],
        "has_answer": True,
        "topic": "hypertension",
    },
    {
        "id": "ret_en_008",
        "split": "validation",
        "language": "en",
        "question": "Why is high blood pressure considered a silent risk factor for heart disease?",
        "expected_doc_ids": ["who_hypertension_en"],
        "has_answer": True,
        "topic": "hypertension",
    },
    {
        "id": "ret_en_009",
        "split": "test",
        "language": "en",
        "question": "What are the symptoms and complications of diabetes?",
        "expected_doc_ids": ["who_diabetes_en"],
        "has_answer": True,
        "topic": "diabetes",
    },
    {
        "id": "ret_en_010",
        "split": "test",
        "language": "en",
        "question": "How can lifestyle changes help prevent or delay type 2 diabetes?",
        "expected_doc_ids": ["who_diabetes_en"],
        "has_answer": True,
        "topic": "diabetes",
    },
    # --- FR (CDC / OMS) ---
    {
        "id": "ret_fr_001",
        "split": "validation",
        "language": "fr",
        "question": "Qu'est-ce que l'asthme et quels sont ses symptômes ?",
        "expected_doc_ids": ["cdc_142067"],
        "has_answer": True,
        "topic": "asthma",
    },
    {
        "id": "ret_fr_002",
        "split": "test",
        "language": "fr",
        "question": "Comment reconnaître une crise d'asthme et quels facteurs peuvent la déclencher ?",
        "expected_doc_ids": ["cdc_142067"],
        "has_answer": True,
        "topic": "asthma",
    },
    {
        "id": "ret_fr_003",
        "split": "test",
        "language": "fr",
        "question": "Quelles sont les causes et la prévention du diabète selon l'OMS ?",
        "expected_doc_ids": ["who_diabetes_fr"],
        "has_answer": True,
        "topic": "diabetes",
    },
    {
        "id": "ret_fr_004",
        "split": "validation",
        "language": "fr",
        "question": "Quelles complications peut entraîner un diabète mal contrôlé ?",
        "expected_doc_ids": ["who_diabetes_fr"],
        "has_answer": True,
        "topic": "diabetes",
    },
    {
        "id": "ret_fr_005",
        "split": "test",
        "language": "fr",
        "question": "Quels sont les risques liés à l'hypertension artérielle ?",
        "expected_doc_ids": ["who_hypertension_fr"],
        "has_answer": True,
        "topic": "hypertension",
    },
    {
        "id": "ret_fr_006",
        "split": "validation",
        "language": "fr",
        "question": "Comment peut-on faire baisser ou prévenir une tension artérielle trop élevée ?",
        "expected_doc_ids": ["who_hypertension_fr"],
        "has_answer": True,
        "topic": "hypertension",
    },
    # --- AR (CDC / WHO) ---
    {
        "id": "ret_ar_001",
        "split": "validation",
        "language": "ar",
        "question": "ما هو مرض الربو وما هي أعراضه؟",
        "expected_doc_ids": ["cdc_142059"],
        "has_answer": True,
        "topic": "asthma",
    },
    {
        "id": "ret_ar_002",
        "split": "test",
        "language": "ar",
        "question": "ما هي العوامل التي قد تثير نوبة الربو؟",
        "expected_doc_ids": ["cdc_142059"],
        "has_answer": True,
        "topic": "asthma",
    },
    {
        "id": "ret_ar_003",
        "split": "test",
        "language": "ar",
        "question": "ما هي مضاعفات مرض السكري وكيف يمكن الوقاية منه؟",
        "expected_doc_ids": ["who_diabetes_ar"],
        "has_answer": True,
        "topic": "diabetes",
    },
    {
        "id": "ret_ar_004",
        "split": "validation",
        "language": "ar",
        "question": "كيف يؤثر داء السكري على صحة الإنسان وما أبرز علاماته؟",
        "expected_doc_ids": ["who_diabetes_ar"],
        "has_answer": True,
        "topic": "diabetes",
    },
    {
        "id": "ret_ar_005",
        "split": "test",
        "language": "ar",
        "question": "ما هو ارتفاع ضغط الدم وما هي أسبابه؟",
        "expected_doc_ids": ["who_hypertension_ar"],
        "has_answer": True,
        "topic": "hypertension",
    },
    {
        "id": "ret_ar_006",
        "split": "validation",
        "language": "ar",
        "question": "ما هي مخاطر ضغط الدم المرتفع وكيف يمكن الحد منها؟",
        "expected_doc_ids": ["who_hypertension_ar"],
        "has_answer": True,
        "topic": "hypertension",
    },
    # --- Out-of-scope / No relevant source (9 questions: 3 EN, 3 FR, 3 AR) ---
    {
        "id": "ret_oos_001",
        "split": "validation",
        "language": "en",
        "question": "How do I renew my passport in Morocco?",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_002",
        "split": "test",
        "language": "en",
        "question": "What is the best Python library for building a REST API?",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_003",
        "split": "test",
        "language": "en",
        "question": "Who won the last football World Cup?",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_004",
        "split": "validation",
        "language": "fr",
        "question": "Quelle est la recette du couscous marocain ?",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_005",
        "split": "test",
        "language": "fr",
        "question": "Comment configurer un pipeline GitHub Actions en YAML ?",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_006",
        "split": "test",
        "language": "fr",
        "question": "Quel est le prix d'un billet de train Fès - Casablanca ?",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_007",
        "split": "validation",
        "language": "ar",
        "question": "ما هي أسعار تذاكر القطار من فاس إلى الدار البيضاء؟",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_008",
        "split": "test",
        "language": "ar",
        "question": "كيف أتعلم البرمجة بلغة بايثون للمبتدئين؟",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
    {
        "id": "ret_oos_009",
        "split": "test",
        "language": "ar",
        "question": "ما هي عاصمة كندا؟",
        "expected_doc_ids": [],
        "has_answer": False,
        "topic": "out_of_scope",
    },
]

# Extra diverse MedlinePlus topics sampled deterministically from the actual corpus
AUTO_EN_TEMPLATES = (
    "What should I know about {title}?",
    "What are the main facts and overview of {title}?",
    "Can you explain the medical topic {title}?",
)


def build_auto_en_samples(
    corpus: dict[str, dict],
    used_doc_ids: set[str],
    target_extra: int = 18,
) -> list[dict]:
    """Deterministically select diverse EN documents from the corpus for broader coverage."""
    candidates = sorted(
        (
            doc
            for did, doc in corpus.items()
            if doc.get("language") == "en"
            and did not in used_doc_ids
            and doc.get("title")
            and len(doc.get("content", "")) >= 300
        ),
        key=lambda d: d["doc_id"],
    )
    if not candidates:
        return []

    step = max(1, len(candidates) // target_extra)
    picked = candidates[::step][:target_extra]

    extras: list[dict] = []
    for idx, doc in enumerate(picked, start=1):
        title = doc["title"].strip()
        template = AUTO_EN_TEMPLATES[(idx - 1) % len(AUTO_EN_TEMPLATES)]
        extras.append(
            {
                "id": f"ret_en_auto_{idx:03d}",
                "split": "validation" if idx % 3 == 0 else "test",
                "language": "en",
                "question": template.format(title=title),
                "expected_doc_ids": [doc["doc_id"]],
                "has_answer": True,
                "topic": doc.get("category") or "general",
            }
        )
    return extras


def build_datasets(corpus: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    retrieval_rows: list[dict] = []
    qa_rows: list[dict] = []
    used_doc_ids: set[str] = set()

    for item in SEED_RETRIEVAL:
        valid_ids = [d for d in item["expected_doc_ids"] if d in corpus]
        if item["has_answer"] and not valid_ids:
            continue
        used_doc_ids.update(valid_ids)
        retrieval_rows.append(
            {
                "id": item["id"],
                "split": item["split"],
                "language": item["language"],
                "question": item["question"],
                "expected_doc_ids": valid_ids,
                "has_answer": item["has_answer"],
                "topic": item["topic"],
            }
        )
        if item["has_answer"] and valid_ids:
            ref_doc = corpus[valid_ids[0]]
            qa_rows.append(
                {
                    "id": item["id"].replace("ret_", "qa_"),
                    "split": item["split"],
                    "language": item["language"],
                    "question": item["question"],
                    "reference_answer": first_sentences(ref_doc["content"]),
                    "source_doc_ids": valid_ids,
                    "source_url": ref_doc.get("url"),
                    "topic": item["topic"],
                }
            )

    for item in build_auto_en_samples(corpus, used_doc_ids, target_extra=18):
        ref_doc = corpus[item["expected_doc_ids"][0]]
        retrieval_rows.append(item)
        qa_rows.append(
            {
                "id": item["id"].replace("ret_", "qa_"),
                "split": item["split"],
                "language": item["language"],
                "question": item["question"],
                "reference_answer": first_sentences(ref_doc["content"]),
                "source_doc_ids": item["expected_doc_ids"],
                "source_url": ref_doc.get("url"),
                "topic": item["topic"],
            }
        )

    return retrieval_rows, qa_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    corpus = load_corpus_by_id()
    retrieval_rows, qa_rows = build_datasets(corpus)
    write_jsonl(RETRIEVAL_OUT, retrieval_rows)
    write_jsonl(QA_OUT, qa_rows)

    print(f"retrieval_test.jsonl: {len(retrieval_rows)} rows -> {RETRIEVAL_OUT}")
    print(
        "  splits:",
        {s: sum(r["split"] == s for r in retrieval_rows) for s in ("validation", "test")},
    )
    print(
        "  languages:",
        {l: sum(r["language"] == l for r in retrieval_rows) for l in ("en", "fr", "ar")},
    )
    print(f"  out_of_scope: {sum(not r['has_answer'] for r in retrieval_rows)}")
    print(f"medical_qa.jsonl: {len(qa_rows)} rows -> {QA_OUT}")


if __name__ == "__main__":
    main()