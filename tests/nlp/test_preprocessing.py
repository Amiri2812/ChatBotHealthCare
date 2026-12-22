
import unittest

from src.nlp.preprocessing import preprocess_text


class TestPreprocessing(unittest.TestCase):

    def test_lowercase(self):
        self.assertEqual(
            preprocess_text("HELLO WORLD"),
            "hello world"
        )

    def test_remove_extra_spaces(self):
        self.assertEqual(
            preprocess_text("  Bonjour    tout   le monde  "),
            "bonjour tout le monde"
        )

    def test_french_accents_preserved(self):
        self.assertEqual(
            preprocess_text("J'ai mal à la tête"),
            "j'ai mal à la tête"
        )

    def test_english_text(self):
        self.assertEqual(
            preprocess_text("I HAVE A HEADACHE"),
            "i have a headache"
        )

    def test_arabic_text(self):
        self.assertEqual(
            preprocess_text(" أَعْرَاضُ الْمَرَضِ "),
            "أَعْرَاضُ الْمَرَضِ"
        )

    def test_punctuation_preserved(self):
        self.assertEqual(
            preprocess_text("Bonjour ! Comment allez-vous ?"),
            "bonjour ! comment allez-vous ?"
        )

    def test_empty_string(self):
        self.assertEqual(preprocess_text(""), "")

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            preprocess_text(None)

    def test_unicode_normalization(self):
        text = "cafe\u0301"
        self.assertEqual(preprocess_text(text), "café")


if __name__ == "__main__":
    unittest.main()
