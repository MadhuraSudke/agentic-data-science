import pytest

from agentic_ds.domain.enums import LLMProvider
from agentic_ds.domain.exceptions import ProviderError
from agentic_ds.domain.schemas import AIInsightReport
from agentic_ds.insights.providers.base import InsightProvider
from agentic_ds.insights.providers.gemini_provider import GeminiProvider
from agentic_ds.insights.providers.ollama_provider import OllamaProvider


def test_adapters_implement_the_interface():
    assert issubclass(OllamaProvider, InsightProvider) and issubclass(GeminiProvider, InsightProvider)
    assert OllamaProvider.name is LLMProvider.OLLAMA and GeminiProvider.name is LLMProvider.GEMINI


def test_ollama_unavailable_maps_to_provider_error(monkeypatch):
    httpx = pytest.importorskip("httpx")

    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(ProviderError):
        OllamaProvider("http://localhost:11434", "m").complete("s", "p", 1.0)


def test_gemini_requires_configuration():
    with pytest.raises(ProviderError) as info:
        GeminiProvider("", "").complete("s", "p", 1.0)
    assert info.value.code == "gemini_not_configured"


def test_report_schema_round_trips():
    rep = AIInsightReport(executive_summary="x")
    assert AIInsightReport.model_validate_json(rep.model_dump_json()) == rep