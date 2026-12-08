"""EDA dashboard (works without a target)."""

from __future__ import annotations

import streamlit as st
from components import charts

from agentic_ds.application.run_service import get_run_service

st.title("Exploratory data analysis")
df = st.session_state.get("working_df")
if df is None:
    st.info("Upload a dataset on the Home page first.")
    st.stop()

eda = get_run_service().orchestrator.explore(df)
st.caption(f"Computed on {len(df)} rows. Duplicates: {eda.duplicates.count} "
           f"({eda.duplicates.percent:.2f}%).")
for note in eda.notes:
    st.warning(note)

if any(m.count for m in eda.missing):
    st.plotly_chart(charts.missing_bar(eda))
else:
    st.success("No missing values.")

st.subheader("Numeric columns")
for s in eda.numeric:
    with st.expander(s.column):
        st.write({"count": s.count, "mean": s.mean, "median": s.median, "std": s.std,
                  "min": s.min, "max": s.max, "skewness": s.skewness,
                  "IQR outliers (flag only)": s.outlier_count})
        if s.hist_counts:
            st.plotly_chart(charts.histogram(s))

st.subheader("Categorical columns")
for c in eda.categorical:
    with st.expander(c.column):
        st.write(f"{c.unique_count} distinct values; top: {c.top_value} ({c.top_percent}%).")
        if c.frequencies:
            st.plotly_chart(charts.category_bar(c))

if eda.correlation:
    st.subheader("Correlation")
    st.plotly_chart(charts.correlation_heatmap(eda.correlation))
    st.caption(eda.correlation.note)