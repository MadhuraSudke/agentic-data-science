"""Permutation importance on held-out data (first-release explainability)."""

from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from agentic_ds.domain.schemas import FeatureImportance
from agentic_ds.modeling.evaluation import SKLEARN_SCORING, finite

METHOD_NOTE = (
    "Permutation importance on the held-out test set: the drop in the primary metric when one "
    "feature's values are shuffled. It reflects this model, not causal effects, and correlated "
    "features can share or mask importance."
)


def permutation_feature_importance(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, primary_metric: str,
    seed: int = 42, n_repeats: int = 5, top_k: int = 15,
) -> list[FeatureImportance]:
    """Top-k features by mean importance (original columns, before encoding)."""
    if len(X_test) < 2:
        return []
    res = permutation_importance(
        pipeline, X_test, y_test, scoring=SKLEARN_SCORING[primary_metric],
        n_repeats=n_repeats, random_state=seed, n_jobs=1)
    rows = [
        FeatureImportance(feature=str(col), importance_mean=finite(m) or 0.0,
                          importance_std=finite(s) or 0.0)
        for col, m, s in zip(X_test.columns, res.importances_mean, res.importances_std, strict=True)
    ]
    return sorted(rows, key=lambda r: -r.importance_mean)[:top_k]