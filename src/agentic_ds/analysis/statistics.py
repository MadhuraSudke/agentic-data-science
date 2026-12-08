"""Canonical numeric/categorical statistics (single implementation per calculation)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from agentic_ds.domain.schemas import CategoricalSummary, NumericSummary

_HIST_BINS = 20
_SAMPLE_LIMIT = 100_000


def _f(x: object) -> float | None:
    """Finite float or None (explicit NaN/inf handling)."""
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clean_numeric(series: pd.Series) -> pd.Series:
    """Coerce to numeric, convert +/-inf to NaN and drop missing."""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def iqr_outlier_mask(values: pd.Series) -> pd.Series:
    """Descriptive IQR flag (1.5 x IQR). Flags only; never deletes."""
    if values.empty:
        return pd.Series(dtype=bool)
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=values.index)
    return (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)


def describe_numeric(series: pd.Series, column: str, seed: int = 42) -> NumericSummary:
    """Summary statistics, outlier flags and histogram data for one column."""
    values = clean_numeric(series)
    if values.empty:
        return NumericSummary(column=column, count=0)
    mask = iqr_outlier_mask(values)
    hist_src = values.sample(_SAMPLE_LIMIT, random_state=seed) if len(values) > _SAMPLE_LIMIT else values
    counts, edges = np.histogram(hist_src, bins=_HIST_BINS)
    return NumericSummary(
        column=column,
        count=int(len(values)),
        mean=_f(values.mean()),
        median=_f(values.median()),
        std=_f(values.std()),
        min=_f(values.min()),
        max=_f(values.max()),
        q25=_f(values.quantile(0.25)),
        q75=_f(values.quantile(0.75)),
        skewness=_f(values.skew()),
        outlier_count=int(mask.sum()),
        outlier_percent=round(100.0 * float(mask.mean()), 4),
        hist_counts=[int(c) for c in counts],
        hist_edges=[float(e) for e in edges],
    )


def describe_categorical(series: pd.Series, column: str, top_n: int = 20) -> CategoricalSummary:
    """Frequency table (truncated to `top_n`), top category and its share."""
    counts = series.dropna().astype(str).value_counts()
    if counts.empty:
        return CategoricalSummary(column=column, unique_count=0)
    total = int(counts.sum())
    return CategoricalSummary(
        column=column,
        unique_count=int(len(counts)),
        top_value=str(counts.index[0]),
        top_percent=round(100.0 * int(counts.iloc[0]) / total, 4),
        frequencies={str(k): int(v) for k, v in counts.head(top_n).items()},
        truncated=len(counts) > top_n,
    )