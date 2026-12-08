"""Deterministic dataset and column profiling. Never mutates the source DataFrame."""

from __future__ import annotations

import hashlib
import warnings
from datetime import datetime

import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from agentic_ds.domain.enums import InferredType, Severity
from agentic_ds.domain.schemas import ColumnProfile, DatasetProfile, Finding, utcnow

_ID_RATIO = 0.95
_MIN_ROWS_FOR_ID = 10
_PARSE_RATIO = 0.95
_MAX_SAMPLES = 3
_MAX_SAMPLE_LEN = 30
_WIDE_COLUMNS = 200
_BOOL_TOKENS = frozenset({"true", "false", "yes", "no"})


def _infer_type(series: pd.Series) -> tuple[InferredType, list[str]]:
    """Infer a semantic type; returns (type, column warnings)."""
    non_null = series.dropna()
    if non_null.empty:
        return InferredType.UNKNOWN, ["All values are missing."]
    if is_bool_dtype(series):
        return InferredType.BOOLEAN, []
    if is_numeric_dtype(series):
        return InferredType.NUMERIC, []
    if is_datetime64_any_dtype(series):
        return InferredType.DATETIME, []

    text = non_null.astype(str).str.strip()
    if set(text.str.lower().unique()) <= _BOOL_TOKENS:
        return InferredType.BOOLEAN, []
    parsed = pd.to_numeric(text, errors="coerce")
    ratio = float(parsed.notna().mean())
    if ratio >= _PARSE_RATIO:
        failed = int(parsed.isna().sum())
        msg = "Numeric values stored as text."
        if failed:
            msg += f" {failed} value(s) failed numeric parsing."
        return InferredType.NUMERIC, [msg]

    sample = text.head(500)
    if sample.str.contains(r"[-/:]", regex=True).mean() >= 0.9:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(sample, errors="coerce", format="mixed")
        if float(dates.notna().mean()) >= 0.9:
            return InferredType.DATETIME, ["Date-like strings detected."]
    return InferredType.CATEGORICAL, []


def _profile_column(series: pd.Series, n_rows: int) -> ColumnProfile:
    non_null = int(series.notna().sum())
    missing = n_rows - non_null
    unique = int(series.nunique(dropna=True))
    inferred, col_warnings = _infer_type(series)
    ratio = unique / non_null if non_null else 0.0

    is_id = (
        n_rows >= _MIN_ROWS_FOR_ID
        and ratio >= _ID_RATIO
        and series.dtype.kind != "f"
        and inferred in {InferredType.CATEGORICAL, InferredType.NUMERIC}
    )
    is_constant = unique == 1
    if is_id:
        col_warnings.append("Looks like an identifier column.")
    if is_constant:
        col_warnings.append("Constant column.")

    # Privacy-aware, bounded samples: identifier columns never expose values.
    samples: list[str] = []
    if not is_id:
        samples = [
            str(v)[:_MAX_SAMPLE_LEN]
            for v in series.dropna().drop_duplicates().head(_MAX_SAMPLES).tolist()
        ]
    return ColumnProfile(
        name=str(series.name),
        inferred_type=inferred,
        pandas_dtype=str(series.dtype),
        non_null_count=non_null,
        missing_count=missing,
        missing_percent=round(100.0 * missing / n_rows, 4) if n_rows else 0.0,
        unique_count=unique,
        unique_ratio=round(ratio, 6),
        sample_values=samples,
        is_candidate_id=is_id,
        is_constant=is_constant,
        warnings=col_warnings,
    )


def _stable_dataset_id(df: pd.DataFrame) -> str:
    """Content-derived ID: identical data yields an identical ID."""
    digest = hashlib.sha256()
    digest.update("|".join(map(str, df.columns)).encode())
    digest.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:32]


def profile_dataset(
    df: pd.DataFrame,
    filename: str,
    dataset_id: str | None = None,
    profiled_at: datetime | None = None,
) -> DatasetProfile:
    """Profile a DataFrame (read-only)."""
    n_rows = len(df)
    columns = [_profile_column(df[c], n_rows) for c in df.columns]
    findings: list[Finding] = []
    if n_rows == 1:
        findings.append(Finding(code="single_row", severity=Severity.WARNING,
                                message="The dataset has only one row."))
    if len(columns) > _WIDE_COLUMNS:
        findings.append(Finding(code="wide_dataset", severity=Severity.WARNING,
                                message=f"The dataset is very wide ({len(columns)} columns)."))
    for col in columns:
        for msg in col.warnings:
            findings.append(Finding(code="column_note", severity=Severity.INFO,
                                    message=msg, column=col.name))
    return DatasetProfile(
        dataset_id=dataset_id or _stable_dataset_id(df),
        filename=filename,
        row_count=n_rows,
        column_count=len(columns),
        columns=columns,
        warnings=findings,
        profiled_at=profiled_at or utcnow(),
    )