"""Home / upload page."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from agentic_ds.application.run_service import get_run_service
from agentic_ds.domain.exceptions import AgenticDSError

service = get_run_service()
settings = service.settings
st.set_page_config(page_title=settings.app_name, layout="wide")
st.title(settings.app_name)
st.caption("Upload a CSV, review quality, explore, and train baseline models. "
           "Analysis runs locally; nothing is sent to a cloud LLM without your consent.")
st.info("Free hosted demos are not appropriate for confidential datasets. "
        "Use synthetic or public, non-sensitive data there.")


def _load(data: bytes, name: str, key: str) -> None:
    try:
        ingest = service.orchestrator.ingest(data, name)
    except AgenticDSError as exc:
        st.error(str(exc))
        return
    for stale in ("quality", "plan", "result", "run", "insights"):
        st.session_state.pop(stale, None)
    st.session_state.update(ingest=ingest, working_df=ingest.df, transformations=[],
                            upload_key=key)
    for w in ingest.meta.warnings:
        st.warning(w)


uploaded = st.file_uploader("Upload a CSV or TSV file", type=["csv", "tsv"])
if uploaded is not None:
    key = f"{uploaded.name}-{uploaded.size}"
    if st.session_state.get("upload_key") != key:
        _load(uploaded.getvalue(), uploaded.name, key)

if st.button("Use bundled synthetic sample"):
    path = Path(settings.sample_dataset_path)
    if path.exists():
        _load(path.read_bytes(), path.name, f"sample-{path.name}")
    else:
        st.error(f"Sample file not found at {path}. Set SAMPLE_DATASET_PATH ([DATASET_PATH]).")

ingest = st.session_state.get("ingest")
if ingest is not None:
    p = ingest.profile
    st.success(f"Loaded {p.filename}: {p.row_count} rows x {p.column_count} columns.")
    st.subheader("Safe preview (first 10 rows)")
    st.dataframe(ingest.df.head(10))
    st.write("Continue on the **Dataset Profile** page.")