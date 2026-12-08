"""Ranked, explained target suggestions. Never selects a target silently."""

from __future__ import annotations

import re

import pandas as pd

from agentic_ds.domain.enums import InferredType
from agentic_ds.domain.schemas import DatasetProfile, TargetSuggestion

NAME_HINTS = frozenset({"target", "label", "class", "churn", "churned", "outcome", "status",
                        "default", "y", "survived", "fraud"})
_MAX_SCORE = 0.9  # heuristics never claim certainty


def suggest_targets(df: pd.DataFrame, profile: DatasetProfile, top_k: int = 5) -> list[TargetSuggestion]:
    """Rank candidate target columns with reasons. The user must confirm one."""
    last = profile.columns[-1].name if profile.columns else None
    out: list[TargetSuggestion] = []
    for col in profile.columns:
        if col.is_candidate_id or col.is_constant or col.missing_percent > 50:
            continue
        if col.inferred_type in {InferredType.DATETIME, InferredType.UNKNOWN}:
            continue
        score, reasons = 0.0, []
        tokens = set(re.split(r"[^a-z0-9]+", col.name.lower()))
        if tokens & NAME_HINTS:
            score += 0.35
            reasons.append("Column name resembles a typical target name.")
        if col.unique_count == 2:
            score += 0.30
            reasons.append("Exactly two distinct values (binary outcome).")
        elif 3 <= col.unique_count <= 10:
            score += 0.15
            reasons.append("Few distinct values (possible multiclass outcome).")
        elif col.inferred_type is InferredType.NUMERIC and col.unique_ratio > 0.05:
            score += 0.05
            reasons.append("Continuous numeric column (possible regression target).")
        if col.name == last:
            score += 0.15
            reasons.append("It is the last column.")
        if score <= 0:
            continue
        warns: list[str] = []
        if not (tokens & NAME_HINTS):
            warns.append("Low-cardinality columns (e.g. gender, contract type) are often features, "
                         "not targets.")
        out.append(TargetSuggestion(column=col.name, score=round(min(score, _MAX_SCORE), 3),
                                    reasons=reasons, warnings=warns))
    return sorted(out, key=lambda s: (-s.score, s.column))[:top_k]