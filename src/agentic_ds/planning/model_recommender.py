"""Rule-based candidate models and task-aware primary metric. Not a promise of 'best'."""

from __future__ import annotations

from agentic_ds.domain.enums import TaskType
from agentic_ds.domain.schemas import ModelRecommendation

HIGHER_IS_BETTER = frozenset({"macro_f1", "weighted_f1"})
_IMBALANCE_PERCENT = 20.0
_LARGE_ROWS = 1000


def recommend_models(
    task: TaskType, n_rows: int, n_features: int, min_class_percent: float | None = None
) -> list[ModelRecommendation]:
    """Suggest baselines from size and class balance."""
    if task is TaskType.ANALYSIS_ONLY:
        return []
    boosted = "hist_gradient_boosting" if n_rows >= _LARGE_ROWS else "gradient_boosting"
    boost_reason = (
        "Histogram boosting scales well to larger row counts."
        if n_rows >= _LARGE_ROWS else "Classic boosting suits smaller datasets."
    )
    if task.is_classification:
        recs = [
            ModelRecommendation(name="logistic_regression", reason="Interpretable linear baseline."),
            ModelRecommendation(name="random_forest", reason="Non-linear, robust to scaling."),
            ModelRecommendation(name=boosted, reason=boost_reason),
        ]
        if min_class_percent is not None and min_class_percent < _IMBALANCE_PERCENT:
            recs[0] = ModelRecommendation(
                name="logistic_regression",
                reason="Baseline; target is imbalanced, so judge it by macro-F1, not accuracy.")
        return recs
    return [
        ModelRecommendation(name="ridge", reason="Regularised linear baseline."),
        ModelRecommendation(name="random_forest", reason="Captures non-linear effects."),
        ModelRecommendation(name=boosted, reason=boost_reason),
    ]


def choose_primary_metric(task: TaskType, min_class_percent: float | None = None) -> str:
    """Primary ranking metric by task and balance (never accuracy alone)."""
    if task is TaskType.REGRESSION:
        return "rmse"
    if min_class_percent is not None and min_class_percent < _IMBALANCE_PERCENT:
        return "macro_f1"
    return "weighted_f1"