"""Synthetic extraction fixtures. No real or generated medical claims."""
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data import extract


class TestExtraction(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.local = self.root / "data/processed/collection_manifest.jsonl"
        self.legacy = self.root / "data/raw/manifest.json"
        self.output = self.root / "data/processed/extracted_documents.jsonl"
        patcher = patch.multiple(
            extract,
            ROOT=self.root,
            LOCAL_MANIFEST_PATH=self.local,
            MANIFEST_PATH=self.legacy,
            OUTPUT_PATH=self.output,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def fixture(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def entry(self, path, **overrides):
        return {
            "file_path": path.relative_to(self.root).as_posix(),
            "language": "en",
            "source": "MOCK",
            "url": "https://example.invalid/fixture",
            "license": "Fictional test data",
            "license_url": "https://example.invalid/terms",
            "retrieved_at": "2026-12-18",
            "updated_at": None,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
            **overrides,
        }

    def write_local(self, entries):
        self.local.parent.mkdir(parents=True, exist_ok=True)
        self.local.write_text(
            "".join(json.dumps(entry) + "\n" for entry in entries),
            encoding="utf-8",
        )

    def write_legacy(self, entries):
        self.legacy.parent.mkdir(parents=True, exist_ok=True)
        self.legacy.write_text(json.dumps(entries), encoding="utf-8")

    def medlineplus_entry(self):
        path = self.fixture(
            "data/raw/en/medlineplus/test.xml",
            """<health-topics>
            <health-topic id="10" language="English" title="Fixture A"
              url="https://medlineplus.gov/mock-a.html" date-created="12/22/2015">
              <full-summary>&lt;p&gt;Test only: not a clinical instruction.&lt;/p&gt;
              &lt;p&gt;Example units: 5 mg.&lt;/p&gt;</full-summary>
              <group>Fixture group</group><site>EXTERNAL LINK TEXT</site>
            </health-topic>
            <health-topic id="11" language="Spanish" title="Fixture ES"
              url="https://medlineplus.gov/spanish/mock.html">
              <full-summary>SPANISH FIXTURE</full-summary>
            </health-topic>
            <health-topic id="12" language="English" title="Fixture B"
              url="https://medlineplus.gov/mock-b.html">
              <full-summary><p>Nested <b>format</b> retained.</p></full-summary>
            </health-topic></health-topics>""",
        )
        return self.entry(
            path, source="MedlinePlus (NLM)", url="https://medlineplus.gov/xml.html"
        )

    def test_medlineplus_separate_topics_and_filtering(self):
        self.write_local([self.medlineplus_entry()])
        rows = extract.run_extraction()
        self.assertEqual([r["doc_id"] for r in rows], ["medlineplus_10", "medlineplus_12"])
        self.assertTrue(all(r["language"] == "en" for r in rows))
        self.assertIn("not a clinical instruction", rows[0]["content"])
        self.assertIn("5 mg", rows[0]["content"])
        self.assertNotIn("EXTERNAL LINK TEXT", rows[0]["content"])
        self.assertNotIn("SPANISH FIXTURE", self.output.read_text(encoding="utf-8"))
        self.assertEqual(rows[0]["url"], "https://medlineplus.gov/mock-a.html")
        self.assertEqual(rows[0]["category"], "Fixture group")
        self.assertIsNone(rows[0]["updated_at"])
        self.assertIn("Nested format retained.", rows[1]["content"])

    def test_legacy_manifest_and_combined_modes(self):
        path = self.fixture("data/raw/fr/example.json", '{"title":"Fixture","text":"Synthetic only"}')
        entry = self.entry(path, id="legacy_fixture", language="fr", format="json")
        entry["local_path"] = entry.pop("file_path")
        self.write_legacy([entry])
        self.assertEqual(extract.run_extraction()[0]["doc_id"], "legacy_fixture")
        self.write_local([self.medlineplus_entry()])
        # Deliberately require replace when selecting a different collection.
        with self.assertRaises(ValueError):
            extract.run_extraction()
        rows = extract.run_extraction([self.local, self.legacy], replace=True)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]["language"], "fr")

    def test_local_idempotence(self):
        self.write_local([self.medlineplus_entry()])
        first = extract.run_extraction()
        original = self.output.read_bytes()
        self.assertEqual(first, extract.run_extraction())
        self.assertEqual(original, self.output.read_bytes())

    def test_bad_hash_is_rejected(self):
        entry = self.medlineplus_entry()
        entry["sha256"] = "0" * 64
        self.write_local([entry])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            extract.run_extraction()
        self.assertFalse(self.output.exists())

    def test_missing_reuse_information_is_rejected(self):
        entry = self.medlineplus_entry()
        entry.pop("license")
        self.write_local([entry])
        with self.assertRaisesRegex(ValueError, "license"):
            extract.run_extraction()

    def test_duplicate_file_is_rejected(self):
        entry = self.medlineplus_entry()
        self.write_local([entry, entry])
        with self.assertRaisesRegex(ValueError, "File listed twice"):
            extract.run_extraction()

    def test_arabic_extraction_requires_arabic_characters(self):
        path = self.fixture("data/raw/ar/cdc_142059_DS1.pdf", "Synthetic fixture")
        entry = self.entry(path, language="ar", source="CDC", format="pdf")
        with patch.object(extract, "extract_pdf", return_value=("Fixture", "Latin text only", None)):
            with self.assertRaisesRegex(ValueError, "No Arabic characters"):
                extract.extract_document(entry)

    @unittest.skipUnless(importlib.util.find_spec("fitz"), "PyMuPDF not installed")
    def test_pdf_bilingual_reverse_exclusion(self):
        import fitz
        path = self.root / "data/raw/fr/cdc_82548_DS1.pdf"
        path.parent.mkdir(parents=True)
        with fitz.open() as document:
            document.new_page().insert_text((50, 50), "Fictional French page")
            document.new_page().insert_text((50, 50), "Fictional English reverse")
            document.save(path)
        entry = self.entry(path, language="fr", source="CDC", format="pdf")
        row = extract.extract_document(entry)
        self.assertEqual(row["doc_id"], "cdc_82548")
        self.assertIn("Fictional French page", row["content"])
        self.assertNotIn("English reverse", row["content"])
        self.assertIsNone(row["updated_at"])

    @unittest.skipUnless(importlib.util.find_spec("bs4"), "BeautifulSoup not installed")
    def test_html_main_content(self):
        path = self.fixture("data/raw/fr/test.html", """
        <html><head><meta property="article:modified_time" content="2025-03-14T00:00:00Z"></head>
        <body><nav>MENU</nav><main><h1>Fixture title</h1>
        <p>Fictional main content</p></main><footer>FOOTER</footer></body></html>""")
        row = extract.extract_document(self.entry(path, format="html", language="fr"))
        self.assertEqual(row["title"], "Fixture title")
        self.assertEqual(row["updated_at"], "2025-03-14")
        self.assertIn("Fictional main content", row["content"])
        self.assertNotIn("MENU", row["content"])


if __name__ == "__main__":
    unittest.main()
