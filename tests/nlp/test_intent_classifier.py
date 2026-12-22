
"""Unit tests for the multilingual intent classifier."""

import unittest

from src.nlp.intent_classifier import IntentClassifier


class TestIntentClassifier(unittest.TestCase):

    def setUp(self):
        self.texts = [
            "Bonjour !",
            "Salut, comment allez-vous ?",
            "What are the symptoms of diabetes?",
            "Quels sont les symptômes du diabète ?",
            "ما هي أعراض مرض السكري؟",
            "How can I prevent diabetes?",
            "Comment prévenir le diabète ?",
            "أهلاً وسهلاً",
        ]

        self.labels = [
            "GREETING",
            "GREETING",
            "SYMPTOMS",
            "SYMPTOMS",
            "SYMPTOMS",
            "PREVENTION",
            "PREVENTION",
            "GREETING",
        ]

    def test_fit_returns_classifier(self):
        classifier = IntentClassifier()

        result = classifier.fit(self.texts, self.labels)

        self.assertIs(result, classifier)

    def test_predict_returns_labels(self):
        classifier = IntentClassifier()
        classifier.fit(self.texts, self.labels)

        predictions = classifier.predict([
            "Bonjour !",
            "What are the symptoms of diabetes?",
        ])

        self.assertEqual(len(predictions), 2)
        self.assertTrue(all(isinstance(p, str) for p in predictions))

    def test_predict_one_returns_intent_and_confidence(self):
        classifier = IntentClassifier()
        classifier.fit(self.texts, self.labels)

        result = classifier.predict_one("Bonjour !")

        self.assertIn("intent", result)
        self.assertIn("confidence", result)
        self.assertIsInstance(result["intent"], str)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_predict_before_fit_raises_error(self):
        classifier = IntentClassifier()

        with self.assertRaises(RuntimeError):
            classifier.predict(["Bonjour !"])

    def test_predict_one_empty_text_raises_error(self):
        classifier = IntentClassifier()
        classifier.fit(self.texts, self.labels)

        with self.assertRaises(ValueError):
            classifier.predict_one("")

    def test_empty_training_data_raises_error(self):
        classifier = IntentClassifier()

        with self.assertRaises(ValueError):
            classifier.fit([], [])

    def test_different_lengths_raise_error(self):
        classifier = IntentClassifier()

        with self.assertRaises(ValueError):
            classifier.fit(
                ["Bonjour !", "Hello!"],
                ["GREETING"],
            )


if __name__ == "__main__":
    unittest.main()
