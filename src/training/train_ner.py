"""Build the NER lexicon from the training groups and evaluate it.

    python src/training/train_ner.py

Two protocols are reported:
  * group split (80/10/10 by group_id): translations/paraphrases never cross sets;
  * unseen-term split: 25% of the terms of each (language, label) are removed
    from the lexicon, to measure generalisation to words never seen.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.nlp.medical_ner import LABELS, MedicalNER  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_groups(rows, seed=42, ratios=(0.8, 0.1, 0.1)):
    """Split by group_id, stratified by scenario (NER_DISEASE, NER_MEDICATION...)."""
    by_scenario = defaultdict(list)
    for g in sorted({r["group_id"] for r in rows}):
        by_scenario[g.rsplit("_", 1)[0]].append(g)
    part = {}
    rng = random.Random(seed)
    for scenario, groups in sorted(by_scenario.items()):
        rng.shuffle(groups)
        n = len(groups)
        a, b = round(ratios[0] * n), round((ratios[0] + ratios[1]) * n)
        for i, g in enumerate(groups):
            part[g] = "train" if i < a else "val" if i < b else "test"
    out = defaultdict(list)
    for r in rows:
        out[part[r["group_id"]]].append(r)
    return out


def build_lexicon(rows, excluded=frozenset()):
    lex = {label: set() for label in LABELS}
    for r in rows:
        for e in r["entities"]:
            if (e["label"], e["text"].casefold()) not in excluded:
                lex[e["label"]].add(e["text"])
    return {k: sorted(v) for k, v in lex.items()}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "support": tp + fn}


def evaluate(ner: MedicalNER, rows):
    """Entity-level exact match: same start, end and label."""
    counts = defaultdict(lambda: [0, 0, 0])  # key -> [tp, fp, fn]
    for r in rows:
        gold = {(e["start"], e["end"], e["label"]) for e in r["entities"]}
        pred = {(e["start"], e["end"], e["label"]) for e in ner.extract(r["text"])}
        for key in ("ALL", r["language"]):
            counts[key][0] += len(gold & pred)
            counts[key][1] += len(pred - gold)
            counts[key][2] += len(gold - pred)
    clean = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        gold = {(e["start"], e["end"], e["label"]) for e in r["entities"]}
        pred = {(e["start"], e["end"], e["label"]) for e in ner.extract(r["text"])}
        for label in LABELS:
            g = {x for x in gold if x[2] == label}
            p = {x for x in pred if x[2] == label}
            clean[label][0] += len(g & p)
            clean[label][1] += len(p - g)
            clean[label][2] += len(g - p)
    res = {k: prf(*counts[k]) for k in ("ALL", "fr", "en", "ar")}
    res.update({k: prf(*clean[k]) for k in LABELS})
    return res


def unseen_term_experiment(rows, seed=42, frac=0.25):
    rng = random.Random(seed)
    terms = defaultdict(set)
    for r in rows:
        for e in r["entities"]:
            terms[(r["language"], e["label"])].add(e["text"].casefold())
    held = set()
    for (lang, label), ts in sorted(terms.items()):
        ts = sorted(ts)
        rng.shuffle(ts)
        held |= {(label, t) for t in ts[: max(1, int(len(ts) * frac))]}
    test = [r for r in rows if any((e["label"], e["text"].casefold()) in held for e in r["entities"])]
    ner = MedicalNER(build_lexicon(rows, excluded=held))
    out = evaluate(ner, test)
    seen = unseen = found_unseen = 0
    for r in test:
        pred = {(e["start"], e["end"], e["label"]) for e in ner.extract(r["text"])}
        for e in r["entities"]:
            if (e["label"], e["text"].casefold()) in held:
                unseen += 1
                found_unseen += (e["start"], e["end"], e["label"]) in pred
    out["unseen_term_recall"] = round(found_unseen / unseen, 4) if unseen else None
    out["n_records"] = len(test)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "nlp" / "entities.jsonl"))
    ap.add_argument("--lexicon-out", default=str(ROOT / "src" / "nlp" / "medical_lexicon.json"))
    ap.add_argument("--metrics-out", default=str(ROOT / "artifacts" / "nlp" / "ner_metrics.json"))
    args = ap.parse_args()

    rows = load_jsonl(Path(args.data))
    parts = split_groups(rows)
    ner_train = MedicalNER(build_lexicon(parts["train"]))
    metrics = {
        "protocol_group_split": {s: evaluate(ner_train, parts[s]) for s in ("val", "test")},
        "protocol_unseen_terms": unseen_term_experiment(rows),
        "sizes": {s: len(v) for s, v in parts.items()},
    }
    # final lexicon: all groups (train+val+test) so the app knows every term
    lexicon = build_lexicon(rows)
    Path(args.lexicon_out).write_text(json.dumps(lexicon, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"group_test_ALL": metrics["protocol_group_split"]["test"]["ALL"],
                      "unseen_ALL": metrics["protocol_unseen_terms"]["ALL"],
                      "unseen_term_recall": metrics["protocol_unseen_terms"]["unseen_term_recall"],
                      "sizes": metrics["sizes"]}, indent=1))


if __name__ == "__main__":
    main()
