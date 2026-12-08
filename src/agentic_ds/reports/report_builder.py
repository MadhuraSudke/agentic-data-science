"""Assemble the machine-readable report from computed results (and optional insights)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from agentic_ds.domain.enums import ModelStatus
from agentic_ds.domain.schemas import AIInsightReport, AnalysisResult, AnalysisRun, utcnow

LIMITATIONS = (
    "Metrics come from a single held-out split and may not generalise to unseen data.",
    "Correlation and feature importance do not imply causation.",
    "The target and task were suggested heuristically and confirmed by the user; they may not "
    "match the business question.",
    "Results depend on data quality, sampling and measurement issues this tool cannot see.",
)


class ReportData(BaseModel):
    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    result: AnalysisResult
    insights: AIInsightReport | None = None
    limitations: list[str] = Field(default_factory=lambda: list(LIMITATIONS))


def build_report(run: AnalysisRun, insights: AIInsightReport | None = None) -> ReportData:
    """Create the report object; requires a successful run."""
    if run.result is None:
        raise ValueError("Cannot build a report for a run without results.")
    return ReportData(run_id=run.run_id, result=run.result, insights=insights)


def model_comparison_rows(result: AnalysisResult) -> list[dict[str, Any]]:
    """Flat rows for tables and CSV export."""
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "roc_auc", "pr_auc",
            "mae", "rmse", "r2", "cv_primary_mean"]
    rows: list[dict[str, Any]] = []
    for m in result.model_results:
        row: dict[str, Any] = {"model": m.model_name, "status": m.status.value,
                               "duration_s": m.duration_seconds, "failure_code": m.failure_code}
        for k in keys:
            if m.status is ModelStatus.SUCCEEDED and k in m.metrics:
                row[k] = m.metrics[k]
        rows.append(row)
    return rows