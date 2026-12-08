import json

import pytest

from agentic_ds.config import Settings
from agentic_ds.domain.enums import LLMProvider, ValidationStatus
from agentic_ds.domain.exceptions import ConsentRequiredError, InsightValidationError, ProviderError
from agentic_ds.domain.schemas import Fact
from agentic_ds.insights.output_schemas import validate_draft
from agentic_ds.insights.providers.base import InsightProvider
from agentic_ds.insights.service import InsightService

FACTS = [Fact(id="F01", label="row_count", value=1000), Fact(id="F02", label="f1", value=0.8013)]


def _draft(**over):
    d = {"executive_summary": "Model reached 0.80 on 1000 rows.", "data_quality_insights": [],
         "eda_insights": [], "model_comparison_interpretation": "One model.",
         "important_features": [], "limitations": ["Single split."],
         "recommended_next_steps": [], "supporting_fact_ids": ["F01", "F02"]}
    d.update(over)
    return json.dumps(d)


def test_valid_json_accepted():
    assert validate_draft(_draft(), FACTS).supporting_fact_ids == ["F01", "F02"]


@pytest.mark.parametrize("raw", [
    "not json",
    _draft(supporting_fact_ids=["F99"]),
    _draft(executive_summary="Accuracy was 91.7%."),
    _draft(executive_summary="This model is production-ready."),
])
def test_invalid_output_rejected(raw):
    with pytest.raises(InsightValidationError):
        validate_draft(raw, FACTS)


class _Fake(InsightProvider):
    name = LLMProvider.OLLAMA
    model = "fake"

    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    def complete(self, system, prompt, timeout_s):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_no_provider_returns_deterministic_only():
    rep = InsightService(Settings()).generate(FACTS)
    assert rep.validation_status is ValidationStatus.UNAVAILABLE


def test_cloud_requires_consent():
    with pytest.raises(ConsentRequiredError):
        InsightService(Settings(), _Fake([_draft()])).generate(FACTS, LLMProvider.GEMINI, False)


def test_retry_once_then_valid():
    p = _Fake(["bad", _draft()])
    rep = InsightService(Settings(), p).generate(FACTS, LLMProvider.OLLAMA)
    assert rep.validation_status is ValidationStatus.VALID and p.calls == 2


def test_two_failures_mark_invalid_and_provider_error_is_graceful():
    p = _Fake(["bad", "still bad"])
    assert InsightService(Settings(), p).generate(
        FACTS, LLMProvider.OLLAMA).validation_status is ValidationStatus.INVALID
    p2 = _Fake([ProviderError("down")])
    assert InsightService(Settings(), p2).generate(
        FACTS, LLMProvider.OLLAMA).validation_status is ValidationStatus.UNAVAILABLE