
"""Unit tests for the multilingual text vectorizer."""

import unittest

from src.nlp.vectorization import TextVectorizer


class TestTextVectorizer(unittest.TestCase):

    def setUp(self):
        self.texts = [
            "Bonjour, quels sont les symptômes du diabète ?",
            "What are the symptoms of diabetes?",
            "ما هي أعراض مرض السكري؟",
        ]

    def test_fit_transform_returns_matrix(self):
        vectorizer = TextVectorizer()
        matrix = vectorizer.fit_transform(self.texts)

        self.assertEqual(matrix.shape[0], 3)
        self.assertGreater(matrix.shape[1], 0)
        self.assertGreater(matrix.nnz, 0)

    def test_transform_before_fit_raises_error(self):
        vectorizer = TextVectorizer()

        with self.assertRaises(RuntimeError):
            vectorizer.transform(self.texts)

    def test_empty_texts_raise_error(self):
        vectorizer = TextVectorizer()

        with self.assertRaises(ValueError):
            vectorizer.fit_transform([])

    def test_empty_string_raises_error(self):
        vectorizer = TextVectorizer()

        with self.assertRaises(ValueError):
            vectorizer.fit_transform(["Bonjour", ""])

    def test_single_string_raises_error(self):
        vectorizer = TextVectorizer()

        with self.assertRaises(TypeError):
            vectorizer.fit_transform("Bonjour")

    def test_transform_keeps_vocabulary_unchanged(self):
        vectorizer = TextVectorizer()
        vectorizer.fit(self.texts)

        original_vocabulary = dict(vectorizer.vectorizer.vocabulary_)

        vectorizer.transform(["Les symptômes du diabète"])

        self.assertEqual(
            original_vocabulary,
            vectorizer.vectorizer.vocabulary_,
        )

    def test_fit_returns_vectorizer(self):
        vectorizer = TextVectorizer()

        result = vectorizer.fit(self.texts)

        self.assertIs(result, vectorizer)


if __name__ == "__main__":
    unittest.main()
