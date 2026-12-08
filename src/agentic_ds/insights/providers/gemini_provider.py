"""Optional Gemini Developer API adapter. Free-tier data terms and quotas apply."""

from __future__ import annotations

from agentic_ds.config import get_logger
from agentic_ds.domain.enums import LLMProvider
from agentic_ds.domain.exceptions import ProviderError
from agentic_ds.insights.providers.base import InsightProvider

logger = get_logger(__name__)


class GeminiProvider(InsightProvider):
    name = LLMProvider.GEMINI

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key  # never logged or stored
        self.model = model

    def complete(self, system: str, prompt: str, timeout_s: float) -> str:
        if not self._api_key or not self.model:
            raise ProviderError("Set GEMINI_API_KEY ([API_KEY]) and GEMINI_MODEL ([GEMINI_MODEL]).",
                                code="gemini_not_configured")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ProviderError("Install the 'llm' extra to use Gemini (google-genai).",
                                code="gemini_dependency_missing") from exc
        try:
            client = genai.Client(api_key=self._api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
                ),
            )
            return response.text or ""
        except Exception as exc:  # noqa: BLE001 - SDK boundary; mapped to a safe error
            status = getattr(exc, "code", None)
            logger.warning("gemini_failed type=%s status=%s", type(exc).__name__, status)
            code = "gemini_rate_limited" if status == 429 else "gemini_request_failed"
            raise ProviderError("Gemini request failed (quota, network or timeout).",
                                code=code) from exc