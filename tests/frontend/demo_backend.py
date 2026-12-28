"""Backend de démonstration avec données fictives (tests de l'interface)."""
from dataclasses import replace

from app.main import create_app
from src.chatbot.pipeline import ConversationPipeline
from src.common.config import load_settings
from tests.fixtures.demo_pipeline import DemoClient, demo_analyzer, demo_retriever


def factory(memory):
    settings = replace(load_settings(environ={}), provider="medgemma",
                       allow_external=False, medgemma_model="fictional-demo")
    return ConversationPipeline(settings, analyzer=demo_analyzer, retriever=demo_retriever,
                                client_factory=lambda _: DemoClient(), memory=memory)


app = create_app(pipeline_factory=factory)
