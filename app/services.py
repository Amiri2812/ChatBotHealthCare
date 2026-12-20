"""Lazy, shared pipeline and aggregate-only metrics."""
from threading import Lock

from src.chatbot.pipeline import ConversationPipeline


class PipelineService:
    def __init__(self, store, factory=ConversationPipeline):
        self.store = store
        self.factory = factory
        self._pipeline = None
        self._lock = Lock()

    def get(self):
        with self._lock:
            if self._pipeline is None:
                self._pipeline = self.factory(memory=self.store.memory)
            return self._pipeline

    def metrics(self):
        with self._lock:
            pipeline = self._pipeline
        if pipeline is None:
            return {"requests": 0, "by_status": {}, "mean_response_time_ms": 0.0}
        return pipeline.metrics.snapshot()
