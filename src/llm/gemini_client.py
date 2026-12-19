"""Gemini Developer API adapter. Network access is opt-in."""
from contextlib import suppress

from src.common.config import Settings
from src.llm.base import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMUnavailableError,
)


class GeminiClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        if not self.settings.allow_external:
            raise LLMConfigurationError("External LLM calls are disabled")
        if not self.settings.gemini_api_key.strip():
            raise LLMConfigurationError("Gemini API key is missing")
        if not system_prompt.strip() or not user_prompt.strip():
            raise LLMGenerationError("System and user prompts must be non-empty")

        # Lazy imports keep other providers usable without the Gemini SDK.
        try:
            from google import genai
            from google.genai import errors, types
            from httpx2 import TransportError
        except ImportError:
            raise LLMConfigurationError("Gemini SDK is not installed") from None

        client = None
        try:
            client = genai.Client(
                vertexai=False,
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=self.settings.timeout_seconds * 1000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            generation_options = {
                "system_instruction": system_prompt,
                "max_output_tokens": self.settings.max_output_tokens,
            }
            # Google documents automatic routing of this legacy alias to
            # Flash-Lite, which removes sampling parameters.
            if self.settings.gemini_model not in {"gemini-2.5-flash", "gemini-3.5-flash-lite"}:
                generation_options["temperature"] = self.settings.temperature
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**generation_options),
            )
            text = response.text
        except errors.APIError as exc:
            if exc.code in (401, 403):
                raise LLMConfigurationError("Gemini authentication or access denied") from None
            if exc.code == 429:
                raise LLMUnavailableError("Gemini quota exceeded") from None
            if exc.code in (408, 500, 502, 503, 504):
                raise LLMUnavailableError("Gemini service unavailable") from None
            raise LLMGenerationError("Gemini rejected the request") from None
        except (TransportError, TimeoutError, OSError):
            raise LLMUnavailableError("Gemini network error or timeout") from None
        except Exception:
            # Do not propagate SDK messages, which may contain request data.
            raise LLMGenerationError("Gemini generation failed") from None
        finally:
            if client is not None:
                with suppress(Exception):
                    client.close()

        if not isinstance(text, str) or not text.strip():
            raise LLMGenerationError("Gemini returned no usable text")
        return text.strip()
