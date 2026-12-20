"""Safety routing tests using fictional examples. No clinical model is required."""
import unittest

from src.chatbot.safety import assess_safety


class SafetyTests(unittest.TestCase):
    def test_explicit_emergencies(self):
        cases = [
            ("fr", "Je n'arrive plus à respirer"),
            ("fr", "J'ai une douleur thoracique"),
            ("fr", "Il a une bouche déviée"),
            ("en", "I can't breathe"),
            ("en", "My chest pain is getting worse"),
            ("en", "She has slurred speech"),
            ("en", "I think I am having a heart attack"),
            ("en", "An elephant sitting on my chest"),
            ("fr", "J'ai mal à la poitrine"),
            ("ar", "لا أستطيع التنفس"),
            ("ar", "عندي ألم في الصدر"),
            ("ar", "لديه نزيف شديد"),
        ]
        for language, text in cases:
            with self.subTest(text=text):
                result = assess_safety(text, language)
                self.assertEqual(result.action, "emergency")
                self.assertTrue(result.message)

    def test_explicit_negations(self):
        for language, text in (
            ("fr", "Je n'ai pas de douleur thoracique"),
            ("en", "I have no chest pain"),
            ("en", "I don't have chest pain"),
            ("ar", "ليس لدي ألم في الصدر"),
        ):
            with self.subTest(text=text):
                self.assertEqual(assess_safety(text, language).action, "continue")

    def test_negation_does_not_hide_second_signal(self):
        for language, text in (
            ("fr", "Pas de douleur thoracique mais je ne peux pas respirer"),
            ("en", "No chest pain but I can't breathe"),
            ("ar", "ليس لدي ألم في الصدر لكن لا أستطيع التنفس"),
        ):
            with self.subTest(text=text):
                self.assertEqual(assess_safety(text, language).action, "emergency")

    def test_ambiguous_and_educational(self):
        self.assertEqual(assess_safety("I feel dizzy", "en").action, "clarify")
        self.assertEqual(assess_safety("Que signifie essoufflement ?", "fr").action, "clarify")
        self.assertEqual(assess_safety("What causes chest pain?", "en").action, "clarify")
        self.assertEqual(assess_safety("What is chest pain? I can't breathe", "en").action, "emergency")

    def test_nlp_is_only_an_extra_signal(self):
        self.assertEqual(assess_safety("Hello", "en", {
            "intent": "EMERGENCY", "confidence": 0.95
        }).action, "clarify")
        self.assertEqual(assess_safety("I can't breathe", "en", {
            "intent": "GREETING", "confidence": 0.99
        }).action, "emergency")

    def test_normal_and_invalid(self):
        self.assertEqual(assess_safety("What is diabetes?", "en").action, "continue")
        with self.assertRaises(ValueError):
            assess_safety("", "fr")
        with self.assertRaises(ValueError):
            assess_safety("Hello", "xx")


if __name__ == "__main__":
    unittest.main()
