"""Offline API tests using fictional evidence and a fake LLM."""
from dataclasses import replace
import unittest

from fastapi.testclient import TestClient

from app.database import SessionStore
from app.main import create_app
from src.chatbot.pipeline import ConversationPipeline
from src.common.config import load_settings

METRICS_TOKEN = "test-only-metrics-token-0123456789abcdef"


class FictionalClient:
    def generate(self, *, system_prompt, user_prompt):
        if "Answer clearly and cautiously in English." in system_prompt:
            return "This is a fictional test answer [fiction_001]."
        return "Cette réponse est une information de test [fiction_001]."


def fake_pipeline(*, memory):
    settings = replace(load_settings(environ={}), provider="medgemma", allow_external=False)
    def analyze(text):
        return {"language": "fr", "intent": "medical_information", "confidence": 0.95,
                "entities": []}
    def retrieve(query, language, top_k):
        return [{"chunk_id": "fiction_001", "doc_id": "fiction_doc",
                 "content": "Passage fictif pour les tests.", "title": "Document de test",
                 "source": "Éditeur fictif", "url": "https://example.invalid/test",
                 "language": "fr", "score": 0.8}]
    return ConversationPipeline(settings, analyzer=analyze, retriever=retrieve,
                                client_factory=lambda _: FictionalClient(), memory=memory)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(pipeline_factory=fake_pipeline,
                                            metrics_token=METRICS_TOKEN))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def session(self, remember=False):
        response = self.client.post("/api/sessions", json={"remember": remember})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return response.json()

    @staticmethod
    def headers(session):
        return {"X-Session-Token": session["session_token"]}

    def chat(self, session, message="Information de test"):
        return self.client.post("/api/chat",
            json={"session_id": session["session_id"], "message": message},
            headers=self.headers(session))

    def test_health_and_openapi_do_not_load_pipeline(self):
        def unavailable(**kwargs):
            raise RuntimeError("private")
        with TestClient(create_app(pipeline_factory=unavailable)) as client:
            self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
            self.assertEqual(client.get("/docs").status_code, 200)
            self.assertIn("/api/chat", client.get("/openapi.json").json()["paths"])

    def test_chat_contract_and_no_store_by_default(self):
        session = self.session()
        response = self.chat(session)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["session_id"], session["session_id"])
        self.assertEqual(data["status"], "answered")
        self.assertEqual(data["sources"][0]["doc_id"], "fiction_doc")
        self.assertIn("response_time_ms", data)
        history = self.client.get("/api/history/" + session["session_id"], headers=self.headers(session))
        self.assertEqual(history.json()["messages"], [])
        self.assertFalse(history.json()["remember"])
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_language_preference(self):
        session = self.session()
        response = self.client.post("/api/chat", json={
            "message": "Information de test", "session_id": session["session_id"], "language": "en"
        }, headers=self.headers(session))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["language"], "en")
        self.assertEqual(self.client.post("/api/chat", json={
            "message": "Test", "session_id": session["session_id"], "language": "es"
        }, headers=self.headers(session)).status_code, 422)

    def test_history_consent_isolation_and_deletion(self):
        first, second = self.session(True), self.session(True)
        self.assertEqual(self.chat(first).status_code, 200)
        path = "/api/history/" + first["session_id"]
        self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(self.client.get(path, headers=self.headers(second)).status_code, 401)
        self.assertEqual(self.client.delete(path, headers=self.headers(second)).status_code, 401)
        stolen = self.client.post("/api/chat", json={"session_id": first["session_id"], "message": "Test"},
                                  headers=self.headers(second))
        self.assertEqual(stolen.status_code, 401)
        history = self.client.get(path, headers=self.headers(first)).json()
        self.assertEqual([m["role"] for m in history["messages"]], ["user", "assistant"])
        self.assertEqual(self.client.get("/api/history/" + second["session_id"],
                                         headers=self.headers(second)).json()["messages"], [])
        self.assertEqual(self.client.delete(path, headers=self.headers(first)).status_code, 204)
        self.assertEqual(self.chat(first).status_code, 200)
        cleared = self.client.get(path, headers=self.headers(first)).json()
        self.assertEqual(cleared["messages"], [])
        self.assertFalse(cleared["remember"])

    def test_metrics_require_separate_admin_token(self):
        session = self.session()
        self.chat(session, "Private fictional question")
        self.assertEqual(self.client.get("/api/metrics").status_code, 401)
        self.assertEqual(self.client.get("/api/metrics", headers=self.headers(session)).status_code, 401)
        response = self.client.get("/api/metrics", headers={"Authorization": "Bearer " + METRICS_TOKEN})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["requests"], 1)
        self.assertNotIn("Private", response.text)
        self.assertNotIn(session["session_id"], response.text)
        with TestClient(create_app(metrics_token="")) as client:
            self.assertEqual(client.get("/api/metrics").status_code, 503)

    def test_invalid_input_never_echoed(self):
        session = self.session()
        for body in ({"message": " "}, {"message": "PRIVATE" * 2000, "session_id": session["session_id"]},
                     {"message": "PRIVATE", "session_id": "../bad"}):
            response = self.client.post("/api/chat", json=body, headers=self.headers(session))
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("PRIVATE", response.text)

    def test_service_failure_is_sanitized(self):
        def broken(**kwargs):
            raise RuntimeError("PRIVATE")
        with TestClient(create_app(pipeline_factory=broken)) as client:
            session = client.post("/api/sessions", json={}).json()
            response = client.post("/api/chat", json={"message": "Test", "session_id": session["session_id"]},
                                   headers=self.headers(session))
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("PRIVATE", response.text)
            urgent = client.post("/api/chat", json={"message": "I cannot breathe",
                "session_id": session["session_id"]}, headers=self.headers(session))
            self.assertEqual(urgent.status_code, 200)
            self.assertEqual(urgent.json()["status"], "emergency")

    def test_expiration_and_capacity(self):
        clock = [0.0]
        store = SessionStore(ttl_seconds=10, max_sessions=1, clock=lambda: clock[0])
        with TestClient(create_app(sessions=store, pipeline_factory=fake_pipeline)) as client:
            session = client.post("/api/sessions", json={"remember": True}).json()
            self.assertEqual(client.post("/api/sessions", json={}).status_code, 503)
            clock[0] = 10
            self.assertEqual(client.get("/api/history/" + session["session_id"],
                                        headers=self.headers(session)).status_code, 401)
            self.assertEqual(client.post("/api/sessions", json={}).status_code, 201)


if __name__ == "__main__":
    unittest.main()
