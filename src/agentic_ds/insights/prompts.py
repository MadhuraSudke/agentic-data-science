"""Versioned prompts. The LLM only explains supplied facts."""

from __future__ import annotations

import json

from agentic_ds.domain.schemas import Fact

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You are a careful data-science assistant. Explain ONLY the supplied facts. "
    "Rules: (1) every number you cite must appear in the facts; (2) cite fact IDs in "
    "supporting_fact_ids; (3) never claim causation (correlation and feature importance are not "
    "causal); (4) never call a model production-ready; (5) always include limitations, "
    "including possible sampling and measurement issues. "
    "Return ONLY a JSON object with exactly these keys: executive_summary (string), "
    "data_quality_insights (string[]), eda_insights (string[]), "
    "model_comparison_interpretation (string), important_features (string[]), "
    "limitations (string[], non-empty), recommended_next_steps (string[]), "
    "supporting_fact_ids (string[]). No markdown, no extra keys."
)


def build_prompt(facts: list[Fact]) -> str:
    """Compact facts-only payload (no raw rows)."""
    return "FACTS:\n" + json.dumps([f.model_dump() for f in facts], indent=2)


def build_repair_prompt(facts: list[Fact], error: str) -> str:
    """Single retry instruction after a validation failure."""
    return (build_prompt(facts) + f"\n\nYour previous answer was rejected: {error}\n"
            "Return corrected JSON only, following every rule.")