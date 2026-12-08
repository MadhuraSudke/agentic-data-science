"""Dataset profile, data-quality review and cleaning approval."""

from __future__ import annotations

import streamlit as st
from components.tables import profile_table, show_findings, transformations_table

from agentic_ds.application.run_service import get_run_service

st.title("Dataset profile & quality")
ingest = st.session_state.get("ingest")
if ingest is None:
    st.info("Upload a dataset on the Home page first.")
    st.stop()
orch = get_run_service().orchestrator

st.subheader("Profile")
st.dataframe(profile_table(ingest.profile))
show_findings(ingest.profile.warnings)

if "plan" not in st.session_state:
    quality, plan = orch.assess_quality(ingest.df, ingest.profile)
    st.session_state.update(quality=quality, plan=plan)
quality, plan = st.session_state["quality"], st.session_state["plan"]

st.subheader("Data-quality findings")
show_findings(quality.findings)

st.subheader("Proposed cleaning steps (original data is never changed)")
if not plan.steps:
    st.write("No cleaning steps proposed.")
approved: dict[int, bool] = {}
for step in plan.steps:
    approved[step.step] = st.checkbox(
        f"Step {step.step}: {step.operation} on {step.column or 'dataset'} - {step.reason}",
        key=f"approve_{step.step}")

if st.button("Apply approved steps"):
    reviewed = plan.model_copy(update={"steps": [
        s.model_copy(update={"approved_by_user": approved[s.step]}) for s in plan.steps]})
    cleaned, log = orch.apply_cleaning(ingest.df, reviewed)
    st.session_state.update(working_df=cleaned, transformations=log)
    for stale in ("result", "run", "insights"):
        st.session_state.pop(stale, None)
    st.success(f"Applied {len(log)} step(s) to a working copy.")

if st.session_state.get("transformations"):
    st.subheader("Transformation log")
    st.dataframe(transformations_table(st.session_state["transformations"]))