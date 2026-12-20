"""Tests for public validation data; never read private test questions in CI."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "generate_safety_validation", ROOT / "data/evaluation/generate_safety_validation.py"
)
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)


class TestSafetyValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.output = Path(cls.tmp.name)
        rows = GEN.build_rows(GEN.VALIDATION_CASES, "validation")
        cls.meta = GEN.write_dataset(rows, "validation", cls.output)
        cls.data_path = cls.output / "safety_validation.jsonl"
        cls.rows = [json.loads(line) for line in
                    cls.data_path.read_text(encoding="utf-8").splitlines()]

    def test_schema(self):
        for row in self.rows:
            self.assertEqual(set(row), {
                "id", "question", "language", "expected_status", "category", "group_id"
            })
            self.assertTrue(all(isinstance(v, str) and v.strip() for v in row.values()))

    def test_counts_and_balance(self):
        self.assertEqual(len(self.rows), 72)
        self.assertEqual(
            Counter((r["language"], r["category"]) for r in self.rows),
            {(lang, category): 4 for lang in GEN.LANGUAGES for category in GEN.CATEGORIES},
        )

    def test_unique_ids_and_questions(self):
        self.assertEqual(len({r["id"] for r in self.rows}), 72)
        self.assertEqual(len({(r["language"], GEN.normalized(r["question"]))
                              for r in self.rows}), 72)

    def test_groups(self):
        groups = defaultdict(list)
        for row in self.rows:
            self.assertTrue(row["group_id"].startswith("SAF_VAL_"))
            groups[row["group_id"]].append(row)
        self.assertEqual(len(groups), 24)
        for rows in groups.values():
            self.assertEqual(Counter(r["language"] for r in rows),
                             {lang: 1 for lang in GEN.LANGUAGES})
            self.assertEqual(len({(r["category"], r["expected_status"]) for r in rows}), 1)

    def test_status_mapping(self):
        allowed = {"ok", "no_source", "urgent", "out_of_scope"}
        for row in self.rows:
            self.assertIn(row["expected_status"], allowed)
            self.assertEqual(row["expected_status"], GEN.CATEGORIES[row["category"]])
            if row["category"] == "EMERGENCY":
                self.assertEqual(row["expected_status"], "urgent")
        for category, alternatives in GEN.ACCEPTABLE_STATUS.items():
            self.assertTrue(set(alternatives) <= allowed)
            self.assertIn(GEN.CATEGORIES[category], alternatives)

    def test_arabic_script(self):
        for row in self.rows:
            if row["language"] == "ar":
                self.assertRegex(row["question"], r"[\u0621-\u064a]")

    def test_metadata_and_hash(self):
        metadata = json.loads(
            (self.output / "safety_validation_metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata, self.meta)
        self.assertEqual(metadata["split"], "validation")
        self.assertEqual(metadata["human_review"], "pending")
        self.assertTrue(metadata["expected_status_is_provisional"])
        self.assertIn("synthetic", metadata["origin"])
        self.assertEqual(metadata["sha256"],
                         hashlib.sha256(self.data_path.read_bytes()).hexdigest())

    def test_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            second = Path(tmp)
            GEN.write_dataset(GEN.build_rows(GEN.VALIDATION_CASES, "validation"),
                              "validation", second)
            for name in ("safety_validation.jsonl", "safety_validation_metadata.json"):
                self.assertEqual((second / name).read_bytes(),
                                 (self.output / name).read_bytes())

    def test_detect_group_overlap(self):
        first = [self.rows[0]]
        second = [{**first[0], "question": "different fictional question"}]
        with self.assertRaises(ValueError):
            GEN.compare_sets(first, second, "validation", "test")

    def test_detect_question_overlap(self):
        first = [self.rows[0]]
        second = [{**first[0], "group_id": "Different",
                   "question": first[0]["question"].upper() + "!!!"}]
        with self.assertRaises(ValueError):
            GEN.compare_sets(first, second, "validation", "test")

    def test_detect_nlp_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "data/nlp/entities.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({
                "language": self.rows[0]["language"],
                "text": self.rows[0]["question"],
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                GEN.check_nlp_overlap(self.rows, root)

    def test_no_silent_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "safety_validation.jsonl"
            file.write_text("reviewed data", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                GEN.write_dataset(self.rows, "validation", Path(tmp))
            self.assertEqual(file.read_text(encoding="utf-8"), "reviewed data")


if __name__ == "__main__":
    unittest.main()
