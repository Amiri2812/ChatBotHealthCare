"""Provider-independent interface proposed for the LLM team.

Implementations must keep system instructions separate from untrusted data.
"""
from typing import Protocol


class LLMClient(Protocol):
    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate text or raise a provider-specific error."""
        ...
