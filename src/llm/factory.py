"""Select an LLM adapter without importing optional inference SDKs."""
from src.common.config import Settings, load_settings
from src.llm.base import LLMClient, LLMConfigurationError


def create_llm(settings: Settings | None = None) -> LLMClient:
    """Create the configured adapter. No network calls or model loading occur here."""
    config = settings if settings is not None else load_settings()

    if config.provider == "gemini":
        from src.llm.gemini_client import GeminiClient

        return GeminiClient(config)
    if config.provider == "medgemma":
        from src.llm.medgemma_client import MedGemmaClient

        return MedGemmaClient(config)
    raise LLMConfigurationError("Unsupported LLM provider")
