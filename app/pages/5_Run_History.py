"""Run history and deletion (requires persistence)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agentic_ds.application.run_service import get_run_service

st.title("Run history")
service = get_run_service()
if service.repository is None:
    st.info("Stateless mode: set DATABASE_URL to keep run history.")
    st.stop()

runs = service.list_runs()
if not runs:
    st.write("No runs yet.")
    st.stop()
st.dataframe(pd.DataFrame([r.model_dump() for r in runs]))
choice = st.selectbox("Run to delete", [r.run_id for r in runs])
if st.button("Delete run metadata and artifacts"):
    service.delete_run(choice)
    st.success("Deleted.")
    st.rerun()