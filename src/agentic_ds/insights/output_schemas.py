"""Structured LLM output schema and grounding validation."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentic_ds.domain.exceptions import InsightValidationError
from agentic_ds.domain.schemas import Fact

_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")
_FORBIDDEN = re.compile(r"production[- ]ready|\bcauses\b|\bcaused by\b", re.IGNORECASE)


class InsightDraft(BaseModel):
    """Exactly what the LLM must return (extra keys are rejected)."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str
    data_quality_insights: list[str]
    eda_insights: list[str]
    model_comparison_interpretation: str
    important_features: list[str]
    limitations: list[str] = Field(min_length=1)
    recommended_next_steps: list[str]
    supporting_fact_ids: list[str]


def _all_text(draft: InsightDraft) -> str:
    parts = [draft.executive_summary, draft.model_comparison_interpretation]
    for items in (draft.data_quality_insights, draft.eda_insights, draft.important_features,
                  draft.limitations, draft.recommended_next_steps):
        parts.extend(items)
    return "\n".join(parts)


def unsupported_numbers(text: str, facts: list[Fact]) -> list[str]:
    """Numbers in `text` that match no supplied fact (bare integers <= 10 are ignored)."""
    values = [float(f.value) for f in facts
              if isinstance(f.value, int | float) and not isinstance(f.value, bool)]
    bad: list[str] = []
    for token in _NUMBER.findall(text):
        num = float(token.rstrip("%"))
        if "." not in token and "%" not in token and abs(num) <= 10:
            continue
        ok = any(abs(num - v) <= max(0.006, 0.005 * abs(v))
                 or abs(num - v * 100) <= max(0.6, 0.005 * abs(v * 100)) for v in values)
        if not ok:
            bad.append(token)
    return bad


def validate_draft(raw: str, facts: list[Fact]) -> InsightDraft:
    """Parse and ground-check raw model output.

    Raises:
        InsightValidationError: malformed JSON, schema violation, unknown fact IDs,
            unsupported numeric claims, causal wording or 'production-ready' claims.
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        draft = InsightDraft.model_validate_json(text)
    except ValidationError as exc:
        raise InsightValidationError(f"Output does not match the schema: {exc.error_count()} error(s).",
                                     code="insight_schema_invalid") from exc
    known = {f.id for f in facts}
    unknown = sorted(set(draft.supporting_fact_ids) - known)
    if unknown:
        raise InsightValidationError(f"Unknown fact IDs: {', '.join(unknown)}.",
                                     code="insight_unknown_fact")
    body = _all_text(draft)
    if _FORBIDDEN.search(body):
        raise InsightValidationError("Causal or 'production-ready' wording is not allowed.",
                                     code="insight_forbidden_claim")
    bad = unsupported_numbers(body, facts)
    if bad:
        raise InsightValidationError(f"Numbers not backed by facts: {', '.join(bad[:5])}.",
                                     code="insight_unsupported_number")
    return draft