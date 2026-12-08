"""Task-aware metrics. Every value is finite or explicitly None with a reason."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)

from agentic_ds.domain.enums import ModelStatus
from agentic_ds.domain.schemas import ModelRunResult
from agentic_ds.planning.model_recommender import HIGHER_IS_BETTER

SKLEARN_SCORING = {
    "macro_f1": "f1_macro",
    "weighted_f1": "f1_weighted",
    "rmse": "neg_root_mean_squared_error",
}


def finite(x: object) -> float | None:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray, classes: Any, proba: np.ndarray | None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Accuracy, balanced accuracy, macro/weighted F1, per-class P/R/F1, confusion matrix, AUCs."""
    labels = list(classes)
    notes: dict[str, str] = {}
    metrics: dict[str, Any] = {
        "accuracy": finite(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": finite(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": finite(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": finite(f1_score(y_true, y_pred, average="weighted", labels=labels,
                                       zero_division=0)),
    }
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    metrics["per_class"] = {
        str(lbl): {"precision": finite(p[i]), "recall": finite(r[i]), "f1": finite(f[i]),
                   "support": int(s[i])}
        for i, lbl in enumerate(labels)
    }
    metrics["confusion_matrix"] = {
        "labels": [str(lbl) for lbl in labels],
        "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

    metrics["roc_auc"] = None
    metrics["pr_auc"] = None
    if proba is None:
        notes["roc_auc"] = "Model provides no probability scores."
    elif y_true.nunique() < 2:
        notes["roc_auc"] = "Test set contains a single class; AUC is undefined."
    elif len(labels) == 2:
        y_bin = (y_true == labels[1]).astype(int)
        metrics["roc_auc"] = finite(roc_auc_score(y_bin, proba[:, 1]))
        metrics["pr_auc"] = finite(average_precision_score(y_bin, proba[:, 1]))
    elif y_true.nunique() == len(labels):
        metrics["roc_auc"] = finite(roc_auc_score(
            y_true, proba, multi_class="ovr", average="macro", labels=labels))
        notes["pr_auc"] = "PR-AUC is reported for binary tasks only."
    else:
        notes["roc_auc"] = "Not every class appears in the test set; multiclass AUC is undefined."
    return metrics, notes


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> tuple[dict[str, Any], dict[str, str]]:
    """MAE, RMSE and R2, with explanations for edge cases."""
    notes: dict[str, str] = {}
    metrics: dict[str, Any] = {
        "mae": finite(mean_absolute_error(y_true, y_pred)),
        "rmse": finite(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": None,
    }
    if y_true.nunique() < 2:
        notes["r2"] = "Test target is constant; R2 is undefined."
    else:
        metrics["r2"] = finite(r2_score(y_true, y_pred))
        if metrics["r2"] is not None and metrics["r2"] < 0:
            notes["r2"] = "Negative R2: the model is worse than predicting the mean."
    return metrics, notes


def select_best(results: list[ModelRunResult], primary_metric: str) -> str | None:
    """Best successful model on the primary metric (indicative, test-set based)."""
    scored = [(r.model_name, r.metrics.get(primary_metric)) for r in results
              if r.status is ModelStatus.SUCCEEDED and r.metrics.get(primary_metric) is not None]
    if not scored:
        return None
    pick = max if primary_metric in HIGHER_IS_BETTER else min
    return pick(scored, key=lambda item: item[1])[0]