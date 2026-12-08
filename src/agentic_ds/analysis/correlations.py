"""Correlation analysis with explicit eligibility rules."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from agentic_ds.analysis.statistics import clean_numeric
from agentic_ds.domain.schemas import CorrelationSummary

_SAMPLE_LIMIT = 100_000
_NOTE = "Correlation does not imply causation."


def analyze_correlation(
    df: pd.DataFrame,
    columns: Iterable[str],
    method: str = "pearson",
    exclude: Iterable[str] = (),
    seed: int = 42,
) -> CorrelationSummary | None:
    """Correlation matrix over eligible numeric columns, or None if fewer than two."""
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")
    skip = set(exclude)
    numeric = {}
    for c in columns:
        if c in skip:
            continue
        s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if clean_numeric(s).nunique() >= 2:
            numeric[c] = s
    if len(numeric) < 2:
        return None
    frame = pd.DataFrame(numeric)
    note = _NOTE
    if len(frame) > _SAMPLE_LIMIT:
        frame = frame.sample(_SAMPLE_LIMIT, random_state=seed)
        note += f" Computed on a random sample of {_SAMPLE_LIMIT} rows."
    corr = frame.corr(method=method)
    matrix = [[None if pd.isna(v) else float(v) for v in row] for row in corr.to_numpy()]
    return CorrelationSummary(method=method, columns=list(corr.columns), matrix=matrix, note=note)