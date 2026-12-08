"""Provider interface. Business logic never calls Gemini or Ollama directly."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agentic_ds.domain.enums import LLMProvider


class InsightProvider(ABC):
    """A text-generation backend that returns a raw JSON string."""

    name: LLMProvider
    model: str

    @abstractmethod
    def complete(self, system: str, prompt: str, timeout_s: float) -> str:
        """Return the model's raw text output.

        Raises:
            ProviderError: if unavailable, misconfigured, timed out or rate-limited.
        """