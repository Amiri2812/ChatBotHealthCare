"""MedGemma adapter interface. Model loading is added in step 5."""
from src.common.config import Settings
from src.llm.base import LLMUnavailableError


class MedGemmaClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        raise LLMUnavailableError("MedGemma integration is not implemented yet")
