"""Provider-independent LLM interface and errors."""
from typing import Protocol, runtime_checkable


class LLMError(Exception):
    """Base error for LLM operations."""


class LLMConfigurationError(LLMError):
    """The selected provider is not configured or permitted."""


class LLMUnavailableError(LLMError):
    """The provider cannot currently be used."""


class LLMGenerationError(LLMError):
    """The provider failed to generate a usable response."""


@runtime_checkable
class LLMClient(Protocol):
    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Return non-empty text or raise an LLMError.

        System instructions must remain separate from untrusted user data.
        Error messages must not contain credentials or medical queries.
        """
        ...
