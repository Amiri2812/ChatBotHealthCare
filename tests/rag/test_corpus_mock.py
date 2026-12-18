import json
import unittest
from pathlib import Path

CORPUS_PATH = (
    Path(__file__).parent
    / "fixtures"
    / "medical_corpus_mock.jsonl"
)

REQUIRED_FIELDS = {
    "doc_id",
    "title",
    "language",
    "content",
    "source",
    "url",
    "category",
    "updated_at",
    "retrieved_at",
}

class TestCorpusMock(unittest.TestCase):

    def test_corpus_format(self):
        documents = []

        with CORPUS_PATH.open("r", encoding="utf-8") as file:
            for line in file:
                document = json.loads(line)

                self.assertTrue(
                    REQUIRED_FIELDS.issubset(document)
                )

                self.assertIn(
                    document["language"],
                    {"fr", "en", "ar"}
                )

                for field in REQUIRED_FIELDS:
                    self.assertIsInstance(document[field], str)
                    self.assertTrue(document[field].strip())

                documents.append(document)

        self.assertGreater(len(documents), 0)

        doc_ids = [doc["doc_id"] for doc in documents]

        self.assertEqual(
            len(doc_ids),
            len(set(doc_ids))
        )

        languages = {doc["language"] for doc in documents}

        self.assertEqual(languages, {"fr", "en", "ar"})

        print(f"\nDocuments valides : {len(documents)}")
        print(f"Langues : {sorted(languages)}")

if __name__ == "__main__":
    unittest.main()