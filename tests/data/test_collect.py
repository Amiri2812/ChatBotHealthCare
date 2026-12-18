"""Unit tests for the medical data collector."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.collect import build_sources, compute_sha256


class TestCollection(unittest.TestCase):

    def test_number_of_sources(self):
        sources = build_sources()
        self.assertEqual(len(sources), 7)

    def test_language_distribution(self):
        sources = build_sources()

        languages = [
            source["language"]
            for source in sources
        ]

        self.assertEqual(languages.count("en"), 1)
        self.assertEqual(languages.count("fr"), 3)
        self.assertEqual(languages.count("ar"), 3)

    def test_unique_filenames(self):
        filenames = [
            source["filename"]
            for source in build_sources()
        ]

        self.assertEqual(
            len(filenames),
            len(set(filenames))
        )

    def test_sha256(self):
        # Fictional test fixture, not medical data.
        content = b"test collection"

        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.txt"
            path.write_bytes(content)

            expected = hashlib.sha256(content).hexdigest()

            self.assertEqual(
                compute_sha256(path),
                expected
            )


if __name__ == "__main__":
    unittest.main()