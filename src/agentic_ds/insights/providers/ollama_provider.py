"""Local Ollama adapter (HTTP API). No data leaves the machine."""

from __future__ import annotations

from agentic_ds.domain.enums import LLMProvider
from agentic_ds.domain.exceptions import ProviderError
from agentic_ds.insights.providers.base import InsightProvider


class OllamaProvider(InsightProvider):
    name = LLMProvider.OLLAMA

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def complete(self, system: str, prompt: str, timeout_s: float) -> str:
        try:
            import httpx
        except ImportError as exc:
            raise ProviderError("Install the 'llm' extra to use Ollama (httpx).",
                                code="ollama_dependency_missing") from exc
        try:
            resp = httpx.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "system": system, "prompt": prompt,
                      "stream": False, "format": "json"},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            return str(resp.json()["response"])
        except httpx.TimeoutException as exc:
            raise ProviderError("Ollama timed out.", code="ollama_timeout") from exc
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise ProviderError("Ollama is unavailable or returned an unexpected response.",
                                code="ollama_unavailable") from exc