"""Auditable cleaning plan: propose, require approval, apply to a copy, log."""

from __future__ import annotations

import pandas as pd

from agentic_ds.domain.enums import InferredType
from agentic_ds.domain.schemas import (
    CleaningPlan,
    DatasetProfile,
    QualityReport,
    TransformationRecord,
    utcnow,
)

OPERATIONS = ("convert_numeric", "trim_whitespace", "drop_duplicates", "drop_column")


def propose_cleaning_plan(
    df: pd.DataFrame, profile: DatasetProfile, report: QualityReport
) -> CleaningPlan:
    """Propose steps; every step starts unapproved. Imputation is NOT done here."""
    steps: list[TransformationRecord] = []

    def add(op: str, col: str | None, reason: str, rows: int = 0, vals: int = 0) -> None:
        steps.append(TransformationRecord(
            step=len(steps) + 1, column=col, operation=op, reason=reason,
            rows_affected=rows, values_affected=vals))

    by_code: dict[str, list] = {}
    for f in report.findings:
        by_code.setdefault(f.code, []).append(f)

    for f in by_code.get("numeric_parse_failures", []):
        add("convert_numeric", f.column, "Numeric values stored as text; unparseable become missing.",
            vals=int(f.details.get("count", 0)))
    for col in profile.columns:
        if col.inferred_type is InferredType.NUMERIC and not pd.api.types.is_numeric_dtype(df[col.name]):
            if not any(s.column == col.name and s.operation == "convert_numeric" for s in steps):
                add("convert_numeric", col.name, "Numeric values stored as text.")
    for f in by_code.get("whitespace_inconsistency", []):
        add("trim_whitespace", f.column, "Trim surrounding whitespace.",
            vals=int(f.details.get("count", 0)))
    for f in by_code.get("duplicate_rows", []):
        add("drop_duplicates", None, "Remove exact duplicate rows.", rows=int(f.details["count"]))
    for f in by_code.get("candidate_id", []):
        add("drop_column", f.column, "Identifier columns usually should not be model features.")
    return CleaningPlan(steps=steps)


def apply_cleaning_plan(
    df: pd.DataFrame, plan: CleaningPlan
) -> tuple[pd.DataFrame, list[TransformationRecord]]:
    """Apply only approved steps to a COPY; return the new frame and the applied log."""
    out = df.copy()
    log: list[TransformationRecord] = []
    for step in plan.steps:
        if not step.approved_by_user:
            continue
        rows = values = 0
        col = step.column
        if step.operation == "convert_numeric" and col in out.columns:
            before = out[col].notna()
            out[col] = pd.to_numeric(out[col].astype(str).str.strip().where(before), errors="coerce")
            values = int((before & out[col].isna()).sum())
        elif step.operation == "trim_whitespace" and col in out.columns:
            original = out[col]
            trimmed = original.where(original.isna(), original.astype(str).str.strip())
            values = int((original.notna() & (original.astype(str) != trimmed.astype(str))).sum())
            out[col] = trimmed
        elif step.operation == "drop_duplicates":
            rows = int(out.duplicated().sum())
            out = out.drop_duplicates().reset_index(drop=True)
        elif step.operation == "drop_column" and col in out.columns:
            out = out.drop(columns=[col])
        else:
            continue
        log.append(step.model_copy(update={
            "rows_affected": rows, "values_affected": values, "timestamp": utcnow()}))
    return out, log