import unittest

from src.chatbot.memory import ConversationMemory


class MemoryTests(unittest.TestCase):
    def test_disabled_by_default(self):
        memory = ConversationMemory()
        self.assertFalse(memory.append("session_a", "user", "Fictional question"))
        self.assertEqual(memory.get_history("session_a"), [])
        self.assertFalse(memory.clear("session_a"))

    def test_isolation_limit_and_copies(self):
        memory = ConversationMemory(enabled=True, max_messages=2)
        memory.append("a", "user", "one")
        memory.append("a", "assistant", "two")
        memory.append("b", "user", "other")
        memory.append("a", "user", "three")
        history = memory.get_history("a")
        self.assertEqual([m["content"] for m in history], ["two", "three"])
        history[0]["content"] = "changed"
        self.assertEqual(memory.get_history("a")[0]["content"], "two")
        self.assertEqual(memory.get_history("b")[0]["content"], "other")

    def test_clear_and_external_prompt(self):
        memory = ConversationMemory(enabled=True)
        memory.append("a", "user", "Fictional")
        self.assertEqual(memory.get_for_prompt("a", external_provider=True), [])
        self.assertEqual(len(memory.get_for_prompt("a", external_provider=False)), 1)
        self.assertTrue(memory.clear("a"))
        self.assertEqual(memory.get_history("a"), [])
        self.assertFalse(memory.clear("a"))

    def test_expiration_and_eviction(self):
        now = [0.0]
        memory = ConversationMemory(enabled=True, ttl_seconds=10, max_sessions=2,
                                    clock=lambda: now[0])
        memory.append("a", "user", "one")
        now[0] = 1
        memory.append("b", "user", "two")
        now[0] = 2
        memory.append("a", "user", "three")
        memory.append("c", "user", "four")
        self.assertEqual(memory.get_history("b"), [])
        self.assertEqual(len(memory.get_history("a")), 2)
        now[0] = 12
        self.assertEqual(memory.get_history("a"), [])
        self.assertEqual(memory.get_history("c"), [])

    def test_validation(self):
        memory = ConversationMemory(enabled=True, max_message_characters=4)
        with self.assertRaises(ValueError):
            memory.append("../other", "user", "test")
        with self.assertRaises(ValueError):
            memory.append("a", "system", "test")
        with self.assertRaises(ValueError):
            memory.append("a", "user", " ")
        self.assertFalse(memory.append("a", "user", "too long"))
        self.assertEqual(memory.get_history("a"), [])
        self.assertNotEqual(memory.new_session_id(), memory.new_session_id())
        self.assertFalse(ConversationMemory(enabled=True, max_messages=0).append("a", "user", "test"))
        with self.assertRaises(ValueError):
            ConversationMemory(max_messages=-1)


if __name__ == "__main__":
    unittest.main()
