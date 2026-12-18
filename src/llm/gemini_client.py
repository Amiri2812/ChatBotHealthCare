"""Gemini adapter interface. The SDK integration is added in step 4."""
from src.common.config import Settings
from src.llm.base import LLMUnavailableError


class GeminiClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        raise LLMUnavailableError("Gemini integration is not implemented yet")
