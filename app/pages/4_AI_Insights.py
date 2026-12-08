"""Optional AI explanations and report downloads."""

from __future__ import annotations

import streamlit as st

from agentic_ds.application.run_service import get_run_service
from agentic_ds.domain.enums import LLMProvider, RunStatus
from agentic_ds.domain.exceptions import ConsentRequiredError
from agentic_ds.insights.service import InsightService, build_facts
from agentic_ds.reports import exporters
from agentic_ds.reports.report_builder import build_report

st.title("AI insights & report")
run = st.session_state.get("run")
if run is None or run.status is not RunStatus.SUCCEEDED or run.result is None:
    st.info("Run an analysis on the Model Lab page first.")
    st.stop()
service = get_run_service()
facts = build_facts(run.result)

st.subheader("Facts that would be sent to the LLM (no raw rows)")
st.json([f.model_dump() for f in facts], expanded=False)

provider = st.radio("LLM provider", list(LLMProvider), format_func=lambda p: p.value,
                    index=list(LLMProvider).index(service.settings.llm_provider), horizontal=True)
consent = False
if provider is LLMProvider.GEMINI:
    st.warning("Gemini free-tier content may be used to improve Google products. "
               "Only the aggregate facts above would be sent.")
    consent = st.checkbox("I consent to sending these facts to the Gemini API")

if st.button("Generate insights"):
    try:
        with st.spinner("Generating..."):
            report = InsightService(service.settings).generate(facts, provider, consent)
        st.session_state["insights"] = report
        service.save_insight(run, report)
    except ConsentRequiredError as exc:
        st.error(str(exc))

insights = st.session_state.get("insights")
if insights is not None:
    st.caption(f"Provider: {insights.provider}; validation: {insights.validation_status.value}")
    if insights.message:
        st.warning(insights.message)
    if insights.executive_summary:
        st.write(insights.executive_summary)
        st.write(insights.model_comparison_interpretation)
        for title, items in (("Data quality", insights.data_quality_insights),
                             ("EDA", insights.eda_insights),
                             ("Important features", insights.important_features),
                             ("Limitations", insights.limitations),
                             ("Next steps", insights.recommended_next_steps)):
            st.markdown(f"**{title}**")
            for item in items:
                st.markdown(f"- {item}")

report = build_report(run, insights)
st.subheader("Downloads")
c1, c2, c3, c4 = st.columns(4)
c1.download_button("Markdown", exporters.to_markdown(report), "report.md", "text/markdown")
c2.download_button("HTML", exporters.to_html(report), "report.html", "text/html")
c3.download_button("JSON", exporters.to_json(report), "report.json", "application/json")
c4.download_button("Model CSV", exporters.model_comparison_csv(report), "models.csv", "text/csv")
if service.repository and st.button("Save exports to the local artifact store"):
    saved = service.save_report_artifacts(run, insights)
    st.success(f"Saved {len(saved)} artifact(s).")