"""Offline demonstration with fictional doubles. Never import into the app."""
import json
from dataclasses import replace

from src.chatbot.pipeline import ConversationPipeline
from src.common.config import load_settings

QUESTION = "Information fictive de démonstration"


def demo_analyzer(text):
    return {"language": "fr", "intent": "medical_information",
            "intent_confidence": 0.95, "entities": []}


def demo_retriever(query, language, top_k=5):
    if query != QUESTION:
        return []
    return [{"chunk_id": "fiction_001", "doc_id": "fiction_doc",
             "content": "Ce passage fictif sert uniquement à tester le parcours.",
             "title": "Document fictif", "source": "Éditeur fictif de test",
             "url": "https://example.invalid/demo", "language": "fr", "score": 0.9}][:top_k]


class DemoClient:
    def generate(self, *, system_prompt, user_prompt):
        return "Voici une réponse fictive de démonstration [fiction_001]."


def main():
    settings = replace(load_settings(environ={}), provider="medgemma", allow_external=False,
                       medgemma_model="fictional-demo")
    pipeline = ConversationPipeline(settings, analyzer=demo_analyzer,
        retriever=demo_retriever, client_factory=lambda _: DemoClient())
    for question in (QUESTION, "Je n'arrive plus à respirer", "Autre question fictive"):
        print(json.dumps(pipeline.generate(question, "demo-session"), ensure_ascii=False))
    print(json.dumps(pipeline.metrics.snapshot(), ensure_ascii=False))


if __name__ == "__main__":
    main()
