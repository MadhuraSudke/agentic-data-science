"""Table builders and finding display helpers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agentic_ds.domain.schemas import (
    AnalysisResult,
    DatasetProfile,
    Finding,
    TransformationRecord,
)
from agentic_ds.reports.report_builder import model_comparison_rows


def profile_table(profile: DatasetProfile) -> pd.DataFrame:
    return pd.DataFrame([{
        "column": c.name, "type": c.inferred_type.value, "dtype": c.pandas_dtype,
        "missing": c.missing_count, "missing %": c.missing_percent, "unique": c.unique_count,
        "id?": c.is_candidate_id, "constant?": c.is_constant,
        "samples": ", ".join(c.sample_values)} for c in profile.columns])


def findings_table(findings: list[Finding]) -> pd.DataFrame:
    return pd.DataFrame([{"severity": f.severity.value, "column": f.column or "(dataset)",
                          "code": f.code, "message": f.message} for f in findings])


def transformations_table(log: list[TransformationRecord]) -> pd.DataFrame:
    return pd.DataFrame([{"step": t.step, "operation": t.operation, "column": t.column,
                          "rows": t.rows_affected, "values": t.values_affected,
                          "reason": t.reason, "approved": t.approved_by_user} for t in log])


def model_table(result: AnalysisResult) -> pd.DataFrame:
    return pd.DataFrame(model_comparison_rows(result))


def show_findings(findings: list[Finding]) -> None:
    """Display warnings next to the affected results."""
    if not findings:
        st.success("No findings.")
        return
    st.dataframe(findings_table(findings))