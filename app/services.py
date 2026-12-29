"""Shared chatbot pipeline and aggregate metrics."""

import os
from threading import Lock

from src.chatbot.pipeline import ConversationPipeline


DEMO_QUESTIONS = frozenset({
    # English
    "What is diabetes?",
    "What is hypertension?",
    "What is asthma?",
    "What are the symptoms of diabetes?",
    "What causes headaches?",

    # French
    "Qu'est-ce que le diabète ?",
    "Qu'est-ce que l'hypertension ?",
    "Quels sont les symptômes de l'asthme ?",
    "Quelles sont les causes des maux de tête ?",

    # Arabic
    "ما هو مرض السكري؟",
    "ما هو ارتفاع ضغط الدم؟",
    "ما هو مرض الربو؟",
})


class PipelineService:
    """Manage a shared and lazily initialized pipeline."""

    def __init__(self, store, factory=ConversationPipeline):
        self.store = store
        self.factory = factory
        self._pipeline = None
        self._lock = Lock()

    def get(self):
        """Return the shared pipeline instance."""

        with self._lock:

            if self._pipeline is None:

                kwargs = {
                    "memory": self.store.memory
                }

                demo_mode = (
                    os.getenv("CHAT_DEMO_MODE", "false")
                    .strip()
                    .lower()
                    == "true"
                )

                # Apply demo settings only to the standard pipeline.
                # Preserve compatibility with injected factories.

                if demo_mode and self.factory is ConversationPipeline:
                    kwargs["fictional_questions"] = DEMO_QUESTIONS

                self._pipeline = self.factory(**kwargs)

            return self._pipeline

    def metrics(self):
        """Return aggregate metrics without conversation data."""

        with self._lock:
            pipeline = self._pipeline

        if pipeline is None:
            return {
                "requests": 0,
                "by_status": {},
                "mean_response_time_ms": 0.0,
            }

        return pipeline.metrics.snapshot()