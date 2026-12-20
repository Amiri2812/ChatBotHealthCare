"""Structural and reproducibility tests for synthetic intent data."""
import csv
import hashlib
import importlib.util
import json
import re
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/nlp/generate_intents.py"
SPEC = importlib.util.spec_from_file_location("generate_intents", SOURCE)
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)

EXPECTED_LANGUAGES = {"fr", "en", "ar"}
EXPECTED_INTENTS = {
    "GREETING", "DISEASE_INFO", "SYMPTOMS", "CAUSES",
    "TREATMENT_INFO", "PREVENTION", "MEDICATION_INFO",
    "EMERGENCY", "OUT_OF_SCOPE",
}


class TestIntentsDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.output = Path(cls.tmp.name)
        cls.meta = GEN.generate(cls.output)
        cls.csv_path = cls.output / "intents.csv"
        with cls.csv_path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            cls.columns = reader.fieldnames
            cls.rows = list(reader)

    def test_schema_and_nonempty_values(self):
        self.assertEqual(
            self.columns, ["id", "text", "language", "intent", "group_id"]
        )
        for row in self.rows:
            self.assertTrue(all(value.strip() for value in row.values()))

    def test_total_and_balance(self):
        self.assertEqual(len(self.rows), 2700)
        self.assertEqual(
            Counter((row["language"], row["intent"]) for row in self.rows),
            {(lang, intent): 100 for lang in EXPECTED_LANGUAGES
             for intent in EXPECTED_INTENTS},
        )

    def test_unique_ids(self):
        ids = [row["id"] for row in self.rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_unique_texts_within_language(self):
        keys = [(row["language"], row["text"].casefold().strip())
                for row in self.rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_group_balance_and_labels(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[row["group_id"]].append(row)
        self.assertEqual(len(groups), 210)
        for items in groups.values():
            intents = {row["intent"] for row in items}
            self.assertEqual(len(intents), 1)
            count = 10 if intents == {"GREETING"} else 4
            self.assertEqual(
                Counter(row["language"] for row in items),
                {lang: count for lang in EXPECTED_LANGUAGES},
            )

    def test_each_variant_has_three_languages(self):
        variants = defaultdict(list)
        for row in self.rows:
            self.assertTrue(row["id"].startswith(row["group_id"] + "_"))
            key, language = row["id"].rsplit("_", 1)
            self.assertEqual(language, row["language"])
            variants[key].append(language)
        self.assertEqual(len(variants), 900)
        for languages in variants.values():
            self.assertEqual(len(languages), 3)
            self.assertEqual(set(languages), EXPECTED_LANGUAGES)

    def test_arabic_script_present(self):
        for row in self.rows:
            if row["language"] == "ar":
                self.assertRegex(row["text"], r"[\u0621-\u064a]")

    def test_synthetic_metadata_and_hash(self):
        metadata = json.loads(
            (self.output / "intents_metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata, self.meta)
        self.assertEqual(metadata["human_review"], "pending")
        self.assertIn("synthetic", metadata["origin"])
        self.assertFalse(metadata["is_independent_final_test_set"])
        self.assertEqual(metadata["rows"], len(self.rows))
        self.assertEqual(metadata["groups"], 210)
        self.assertEqual(metadata["sha256"],
                         hashlib.sha256(self.csv_path.read_bytes()).hexdigest())

    def test_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            second = Path(tmp)
            GEN.generate(second)
            for name in ("intents.csv", "intents_metadata.json"):
                self.assertEqual((second / name).read_bytes(),
                                 (self.output / name).read_bytes())

    def test_no_silent_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            target = output / "intents.csv"
            target.write_text("manually reviewed content", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                GEN.generate(output)
            self.assertEqual(target.read_text(encoding="utf-8"),
                             "manually reviewed content")


if __name__ == "__main__":
    unittest.main()
