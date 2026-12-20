"""Test deterministic synthetic NER generation without requiring data in Git."""
import hashlib
import importlib.util
import json
import tempfile
import unicodedata
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "generate_entities", ROOT / "data/nlp/generate_entities.py"
)
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)

LANGUAGES = {"fr", "en", "ar"}
LABELS = {"DISEASE", "SYMPTOM", "MEDICATION", "BODY_PART"}


class TestEntitiesDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.output = Path(cls.tmp.name)
        cls.meta = GEN.generate(cls.output)
        cls.data_path = cls.output / "entities.jsonl"
        with cls.data_path.open(encoding="utf-8") as f:
            cls.rows = [json.loads(line) for line in f]

    def test_schema_and_nonempty_values(self):
        for row in self.rows:
            self.assertEqual(set(row), {"id", "text", "language", "group_id", "entities"})
            for field in ("id", "text", "language", "group_id"):
                self.assertIsInstance(row[field], str)
                self.assertTrue(row[field].strip())
            self.assertIsInstance(row["entities"], list)

    def test_total_and_language_balance(self):
        self.assertEqual(len(self.rows), 1500)
        self.assertEqual(Counter(r["language"] for r in self.rows),
                         {lang: 500 for lang in LANGUAGES})

    def test_unique_ids_and_texts(self):
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))
        self.assertEqual(len({(r["language"], r["text"].casefold())
                              for r in self.rows}), len(self.rows))

    def test_annotated_offsets_and_labels(self):
        counts = Counter()
        for row in self.rows:
            text = row["text"]
            self.assertEqual(text, unicodedata.normalize("NFC", text))
            previous_end = 0
            for e in row["entities"]:
                self.assertEqual(set(e), {"text", "label", "start", "end"})
                self.assertIn(e["label"], LABELS)
                self.assertIs(type(e["start"]), int)
                self.assertIs(type(e["end"]), int)
                self.assertGreaterEqual(e["start"], previous_end)
                self.assertGreater(e["end"], e["start"])
                self.assertLessEqual(e["end"], len(text))
                self.assertEqual(text[e["start"]:e["end"]], e["text"])
                counts[e["label"]] += 1
                previous_end = e["end"]
        self.assertEqual(dict(counts), {
            "DISEASE": 576, "SYMPTOM": 780, "MEDICATION": 576, "BODY_PART": 300
        })
        self.assertEqual(sum(counts.values()), 2232)

    def test_groups(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[row["group_id"]].append(row)
        self.assertEqual(len(groups), 100)
        for rows in groups.values():
            self.assertEqual(Counter(r["language"] for r in rows),
                             {lang: 5 for lang in LANGUAGES})

    def test_category_distribution(self):
        counts = Counter(r["group_id"].rsplit("_", 1)[0] for r in self.rows)
        self.assertEqual(dict(counts), {
            "NER_DISEASE": 300, "NER_MEDICATION": 300,
            "NER_SYMPTOM_BODY": 300, "NER_DISEASE_SYMPTOM": 225,
            "NER_MEDICATION_SYMPTOM": 225, "NER_EMPTY": 150
        })

    def test_translation_variants(self):
        variants = defaultdict(list)
        for row in self.rows:
            self.assertTrue(row["id"].startswith(row["group_id"] + "_"))
            variant, lang = row["id"].rsplit("_", 1)
            self.assertEqual(lang, row["language"])
            variants[variant].append(row)
        self.assertEqual(len(variants), 500)
        for rows in variants.values():
            self.assertEqual(len(rows), 3)
            self.assertEqual({r["language"] for r in rows}, LANGUAGES)
            # Equivalent label multiplicities; word order may differ.
            signatures = {
                tuple(sorted(Counter(e["label"] for e in r["entities"]).items()))
                for r in rows
            }
            self.assertEqual(len(signatures), 1)

    def test_empty_entities(self):
        counts = Counter(r["language"] for r in self.rows if not r["entities"])
        self.assertEqual(counts, {lang: 50 for lang in LANGUAGES})
        for row in self.rows:
            self.assertEqual(not row["entities"],
                             row["group_id"].startswith("NER_EMPTY_"))

    def test_repeated_entities(self):
        repeated = Counter()
        for row in self.rows:
            values = Counter((e["label"], e["text"]) for e in row["entities"])
            if any(count > 1 for count in values.values()):
                repeated[row["language"]] += 1
        self.assertEqual(set(repeated), LANGUAGES)
        self.assertTrue(all(n > 0 for n in repeated.values()))

    def test_negations_keep_mentions(self):
        # Exact fixture renders, covering negation in all three languages.
        samples = [
            ("Je ne prends pas {m}.", "le ~paracétamol", "fr", "paracétamol"),
            ("I'm not taking {m}.", "paracetamol", "en", "paracetamol"),
            ("أنا لا أتناول {m}.", "الباراسيتامول", "ar", "الباراسيتامول"),
        ]
        for template, value, language, surface in samples:
            text, entities = GEN.render(template, {"m": value}, language)
            self.assertEqual(len(entities), 1)
            self.assertEqual(entities[0]["text"], surface)
            self.assertEqual(entities[0]["label"], "MEDICATION")
            # Render test is independent from which rotating variants were selected.
            self.assertEqual(text[entities[0]["start"]:entities[0]["end"]], surface)
        counts = Counter()
        for r in self.rows:
            if r["entities"] and any(marker in r["text"] for marker in
                    (" ne ", "don't ", "not taking", " no longer ", "لا ", "لم ")):
                counts[r["language"]] += 1
        self.assertEqual(set(counts), LANGUAGES)

    def test_arabic_script_presence(self):
        for row in self.rows:
            if row["language"] == "ar":
                self.assertRegex(row["text"], r"[\u0621-\u064a]")
                for e in row["entities"]:
                    self.assertRegex(e["text"], r"[\u0621-\u064a]")

    def test_metadata_and_hash(self):
        meta = json.loads((self.output / "entities_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta, self.meta)
        self.assertEqual(meta["human_review"], "pending")
        self.assertFalse(meta["is_independent_final_test_set"])
        self.assertIn("synthetic", meta["origin"])
        self.assertEqual(meta["sha256"], hashlib.sha256(self.data_path.read_bytes()).hexdigest())
        self.assertEqual(meta["rows"], 1500)
        self.assertEqual(meta["entity_count"], 2232)

    def test_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            second = Path(tmp)
            GEN.generate(second)
            for name in ("entities.jsonl", "entities_metadata.json"):
                self.assertEqual((self.output / name).read_bytes(),
                                 (second / name).read_bytes())

    def test_no_silent_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "entities.jsonl"
            target.write_text("reviewed data", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                GEN.generate(Path(tmp))
            self.assertEqual(target.read_text(encoding="utf-8"), "reviewed data")


if __name__ == "__main__":
    unittest.main()
