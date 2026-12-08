"""Data-quality detection. Reports findings; never modifies data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentic_ds.domain.enums import InferredType, Severity
from agentic_ds.domain.schemas import DatasetProfile, Finding, QualityReport

_NEAR_CONSTANT_SHARE = 0.99
_HIGH_CARDINALITY = 50
_IMBALANCE_PERCENT = 10.0
_LEAKAGE_CORR = 0.98
# Ranges applied only to exactly-named columns where the rule is well known.
KNOWN_RANGES: dict[str, tuple[float, float]] = {"age": (0.0, 120.0)}


def _f(code: str, sev: Severity, msg: str, col: str | None = None, **details: object) -> Finding:
    return Finding(code=code, severity=sev, message=msg, column=col, details=dict(details))


def run_quality_checks(
    df: pd.DataFrame, profile: DatasetProfile, target: str | None = None
) -> QualityReport:
    """Return findings for the dataset; `target` enables imbalance/leakage checks."""
    out: list[Finding] = []
    n = len(df)

    dup = int(df.duplicated().sum())
    if dup:
        out.append(_f("duplicate_rows", Severity.WARNING,
                      f"{dup} exact duplicate row(s) ({100 * dup / n:.2f}%).", count=dup))

    for col in profile.columns:
        s = df[col.name]
        if col.missing_count:
            sev = Severity.WARNING if col.missing_percent >= 20 else Severity.INFO
            out.append(_f("missing_values", sev,
                          f"{col.missing_count} missing ({col.missing_percent:.2f}%).",
                          col.name, count=col.missing_count))
        if col.is_constant:
            out.append(_f("constant_column", Severity.WARNING, "Constant column.", col.name))
        elif col.non_null_count and s.value_counts(normalize=True).iloc[0] >= _NEAR_CONSTANT_SHARE:
            out.append(_f("near_constant_column", Severity.INFO,
                          "Near-constant column (one value >= 99%).", col.name))
        if col.is_candidate_id:
            out.append(_f("candidate_id", Severity.WARNING,
                          "Candidate identifier column; review before modelling.", col.name))

        if col.inferred_type is InferredType.NUMERIC and not pd.api.types.is_numeric_dtype(s):
            present = s.dropna()
            coerced = pd.to_numeric(present.astype(str).str.strip(), errors="coerce")
            failed = int(coerced.isna().sum())
            if failed:
                out.append(_f("numeric_parse_failures", Severity.WARNING,
                              f"{failed} value(s) cannot be parsed as numbers.",
                              col.name, count=failed))

        if col.inferred_type is InferredType.CATEGORICAL:
            present = s.dropna().astype(str)
            padded = int((present != present.str.strip()).sum())
            if padded:
                out.append(_f("whitespace_inconsistency", Severity.INFO,
                              f"{padded} value(s) have leading/trailing whitespace.",
                              col.name, count=padded))
            stripped = present.str.strip().unique()
            if len(stripped) > len({v.lower() for v in stripped}):
                out.append(_f("case_inconsistency", Severity.INFO,
                              "Values differ only by letter case.", col.name))
            if col.unique_count > _HIGH_CARDINALITY:
                out.append(_f("high_cardinality", Severity.WARNING,
                              f"{col.unique_count} distinct categories.", col.name))

        rule = KNOWN_RANGES.get(col.name.lower())
        if rule and pd.api.types.is_numeric_dtype(s):
            bad = int(((s < rule[0]) | (s > rule[1])).sum())
            if bad:
                out.append(_f("suspicious_range", Severity.WARNING,
                              f"{bad} value(s) outside {rule[0]}..{rule[1]}.", col.name, count=bad))

    if target is not None and target in df.columns:
        out.extend(_target_checks(df, profile, target))
    return QualityReport(findings=out)


def _target_checks(df: pd.DataFrame, profile: DatasetProfile, target: str) -> list[Finding]:
    out: list[Finding] = []
    y = df[target]
    by_name = {c.name: c for c in profile.columns}
    tcol = by_name[target]
    if tcol.inferred_type in {InferredType.CATEGORICAL, InferredType.BOOLEAN} or tcol.unique_count <= 10:
        shares = y.value_counts(normalize=True) * 100
        if len(shares) and float(shares.min()) < _IMBALANCE_PERCENT:
            out.append(_f("class_imbalance", Severity.WARNING,
                          f"Smallest class is {shares.min():.2f}% of the target.", target))
    y_num = pd.to_numeric(y, errors="coerce")
    for col in profile.columns:
        if col.name == target:
            continue
        s = df[col.name]
        same = bool(s.astype(str).equals(y.astype(str)))
        if same:
            out.append(_f("possible_leakage", Severity.ERROR,
                          "Column is identical to the target.", col.name))
            continue
        if pd.api.types.is_numeric_dtype(s) and y_num.notna().sum() > 2:
            corr = s.replace([np.inf, -np.inf], np.nan).corr(y_num)
            if pd.notna(corr) and abs(corr) >= _LEAKAGE_CORR:
                out.append(_f("possible_leakage", Severity.WARNING,
                              f"Correlation with target is {corr:.3f}; check for leakage.",
                              col.name))
    return out