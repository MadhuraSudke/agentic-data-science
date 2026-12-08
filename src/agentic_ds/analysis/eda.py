"""Exploratory data analysis; works with or without a target."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from agentic_ds.analysis.correlations import analyze_correlation
from agentic_ds.analysis.statistics import describe_categorical, describe_numeric
from agentic_ds.domain.enums import InferredType
from agentic_ds.domain.schemas import (
    CategoricalSummary,
    ClassBalance,
    ColumnMissing,
    DatasetProfile,
    DuplicateSummary,
    EDAReport,
    NumericSummary,
)

__all__ = [
    "analyze_class_balance",
    "analyze_correlation",
    "analyze_duplicates",
    "analyze_categorical_features",
    "analyze_missing_values",
    "analyze_numerical_distributions",
    "run_eda",
]

_IMBALANCE_PERCENT = 20.0


def analyze_missing_values(df: pd.DataFrame) -> list[ColumnMissing]:
    n = len(df)
    return [
        ColumnMissing(column=str(c), count=int(df[c].isna().sum()),
                      percent=round(100.0 * int(df[c].isna().sum()) / n, 4) if n else 0.0)
        for c in df.columns
    ]


def analyze_duplicates(df: pd.DataFrame) -> DuplicateSummary:
    n = len(df)
    count = int(df.duplicated().sum())
    return DuplicateSummary(count=count, percent=round(100.0 * count / n, 4) if n else 0.0)


def analyze_categorical_features(df: pd.DataFrame, columns: Iterable[str]) -> list[CategoricalSummary]:
    return [describe_categorical(df[c], c) for c in columns]


def analyze_numerical_distributions(
    df: pd.DataFrame, columns: Iterable[str], seed: int = 42
) -> list[NumericSummary]:
    return [describe_numeric(df[c], c, seed) for c in columns]


def analyze_class_balance(df: pd.DataFrame, target: str) -> ClassBalance | None:
    """Per-class counts and percentages for every class of the target."""
    y = df[target].dropna().astype(str)
    if y.empty:
        return None
    counts = y.value_counts()
    pct = (counts / counts.sum() * 100).round(4)
    min_pct = float(pct.min())
    return ClassBalance(
        classes={str(k): int(v) for k, v in counts.items()},
        percentages={str(k): float(v) for k, v in pct.items()},
        min_class_percent=min_pct,
        is_imbalanced=min_pct < _IMBALANCE_PERCENT,
    )


def run_eda(
    df: pd.DataFrame, profile: DatasetProfile, target: str | None = None, seed: int = 42
) -> EDAReport:
    """Compute the full EDA report from computed values only (no LLM involved)."""
    numeric = [c.name for c in profile.columns if c.inferred_type is InferredType.NUMERIC]
    categorical = [
        c.name for c in profile.columns
        if c.inferred_type in {InferredType.CATEGORICAL, InferredType.BOOLEAN}
    ]
    notes: list[str] = []
    cat = analyze_categorical_features(df, categorical)
    if any(s.truncated for s in cat):
        notes.append("High-cardinality categorical charts are truncated to the 20 most frequent values.")
    corr = analyze_correlation(df, numeric, exclude=[target] if target else (), seed=seed)
    if corr is None:
        notes.append("Correlation skipped: fewer than two eligible numeric columns.")
    return EDAReport(
        missing=analyze_missing_values(df),
        duplicates=analyze_duplicates(df),
        numeric=analyze_numerical_distributions(df, numeric, seed),
        categorical=cat,
        correlation=corr,
        class_balance=analyze_class_balance(df, target) if target and target in df.columns else None,
        notes=notes,
    )