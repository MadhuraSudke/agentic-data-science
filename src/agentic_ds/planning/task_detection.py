"""Task inference from a user-selected target; unsupported cases explained, not crashed."""

from __future__ import annotations

import pandas as pd

from agentic_ds.domain.enums import TaskType
from agentic_ds.domain.schemas import TaskDecision

MAX_CLASSES = 50
_REGRESSION_MIN_UNIQUE = 10
_REGRESSION_MIN_RATIO = 0.05


def infer_task(df: pd.DataFrame, target: str) -> TaskDecision:
    """Suggest a task type. The user must still confirm or override it."""
    y = df[target].dropna()
    n_unique = int(y.nunique())
    if y.empty:
        return TaskDecision(task_type=TaskType.ANALYSIS_ONLY, supported=False,
                            reason="The target column has no non-missing values.")
    if n_unique < 2:
        return TaskDecision(task_type=TaskType.ANALYSIS_ONLY, supported=False, class_count=n_unique,
                            reason="The target has a single value; there is nothing to predict.")
    numeric = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    if numeric and n_unique > max(_REGRESSION_MIN_UNIQUE, _REGRESSION_MIN_RATIO * len(y)):
        return TaskDecision(task_type=TaskType.REGRESSION, supported=True,
                            reason=f"Numeric target with {n_unique} distinct values.")
    if n_unique > MAX_CLASSES:
        return TaskDecision(task_type=TaskType.ANALYSIS_ONLY, supported=False, class_count=n_unique,
                            reason=f"{n_unique} classes exceeds the supported limit of {MAX_CLASSES}; "
                                   "free-text or ID-like targets are not supported.")
    if n_unique == 2:
        return TaskDecision(task_type=TaskType.BINARY_CLASSIFICATION, supported=True,
                            class_count=2, reason="Target has two classes.")
    return TaskDecision(task_type=TaskType.MULTICLASS_CLASSIFICATION, supported=True,
                        class_count=n_unique, reason=f"Target has {n_unique} classes.")