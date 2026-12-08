"""LLM insight service: facts in, validated structured insights out; never breaks the app."""

from __future__ import annotations

from agentic_ds.config import Settings, get_logger
from agentic_ds.domain.enums import LLMProvider, ModelStatus, Severity, ValidationStatus
from agentic_ds.domain.exceptions import (
    ConsentRequiredError,
    InsightValidationError,
    ProviderError,
)
from agentic_ds.domain.schemas import AnalysisResult, ModelRunResult, AIInsightReport, Fact, utcnow
from agentic_ds.insights.output_schemas import validate_draft
from agentic_ds.insights.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_prompt,
    build_repair_prompt,
)
from agentic_ds.insights.providers.base import InsightProvider

logger = get_logger(__name__)
DEFAULT_TIMEOUT_S = 300.0


def build_facts(result: AnalysisResult) -> list[Fact]:
    """Aggregate, non-identifying facts computed by Python (never raw rows)."""
    facts: list[Fact] = []

    def add(label: str, value: float | int | str) -> None:
        facts.append(Fact(id=f"F{len(facts) + 1:02d}", label=label, value=value))

    add("row_count", result.dataset.row_count)
    add("column_count", result.dataset.column_count)
    add("columns_with_missing_values", sum(1 for m in result.eda.missing if m.count > 0))
    add("duplicate_rows", result.eda.duplicates.count)
    add("duplicate_percent", round(result.eda.duplicates.percent, 2))
    add("quality_warnings", sum(1 for f in result.quality.findings if f.severity is Severity.WARNING))
    cfg = result.config
    if cfg.target_column:
        add("target_column", cfg.target_column)
        add("task_type", cfg.task_type.value)
    if result.eda.class_balance:
        add("smallest_class_percent", round(result.eda.class_balance.min_class_percent, 2))
    if result.primary_metric:
        add("primary_metric", result.primary_metric)
        ok: list[ModelRunResult] = [m for m in result.model_results
                                    if m.status is ModelStatus.SUCCEEDED]
        for m in ok:
            value = m.metrics.get(result.primary_metric)
            if value is not None:
                add(f"{m.model_name}_{result.primary_metric}", round(float(value), 4))
    if result.best_model:
        add("best_model_on_primary_metric", result.best_model)
    for i, imp in enumerate(result.feature_importance[:5], start=1):
        add(f"important_feature_{i}", imp.feature)
        add(f"important_feature_{i}_importance", round(imp.importance_mean, 4))
    return facts


def _unavailable(provider: str, model: str | None, message: str,
                 status: ValidationStatus = ValidationStatus.UNAVAILABLE) -> AIInsightReport:
    return AIInsightReport(provider=provider, model=model, prompt_version=PROMPT_VERSION,
                           validation_status=status, message=message, generated_at=utcnow())


def build_provider(choice: LLMProvider, settings: Settings) -> InsightProvider:
    """Construct the adapter for `choice` (imports are lazy)."""
    if choice is LLMProvider.OLLAMA:
        from agentic_ds.insights.providers.ollama_provider import OllamaProvider
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
    if choice is LLMProvider.GEMINI:
        from agentic_ds.insights.providers.gemini_provider import GeminiProvider
        return GeminiProvider(settings.gemini_api_key, settings.gemini_model)
    raise ProviderError("No LLM provider selected.", code="provider_none")


class InsightService:
    """Generates grounded insights; failures degrade to a deterministic-only report."""

    def __init__(self, settings: Settings, provider: InsightProvider | None = None) -> None:
        self._settings = settings
        self._provider = provider

    def generate(self, facts: list[Fact], choice: LLMProvider | None = None,
                 cloud_consent: bool = False) -> AIInsightReport:
        """Return a validated report, or an 'unavailable'/'invalid' placeholder.

        Raises:
            ConsentRequiredError: Gemini requested without explicit consent.
        """
        choice = choice or self._settings.llm_provider
        if choice is LLMProvider.NONE:
            return _unavailable("none", None, "LLM disabled; deterministic report only.")
        if choice is LLMProvider.GEMINI and not cloud_consent:
            raise ConsentRequiredError("Explicit consent is required before sending facts to Gemini.")
        try:
            provider = self._provider or build_provider(choice, self._settings)
        except ProviderError as exc:
            return _unavailable(choice.value, None, str(exc))

        prompt = build_prompt(facts)
        last_error = ""
        for attempt in range(2):  # one retry with a repair instruction
            try:
                raw = provider.complete(SYSTEM_PROMPT, prompt, DEFAULT_TIMEOUT_S)
            except ProviderError as exc:
                logger.warning("provider_error code=%s", exc.code)
                return _unavailable(choice.value, provider.model, str(exc))
            try:
                draft = validate_draft(raw, facts)
            except InsightValidationError as exc:
                last_error = str(exc)
                prompt = build_repair_prompt(facts, last_error)
                continue
            return AIInsightReport(
                **draft.model_dump(), provider=choice.value, model=provider.model,
                prompt_version=PROMPT_VERSION, generated_at=utcnow(),
                validation_status=ValidationStatus.VALID)
        return _unavailable(choice.value, provider.model,
                            f"Model output failed validation after one retry: {last_error}",
                            ValidationStatus.INVALID)