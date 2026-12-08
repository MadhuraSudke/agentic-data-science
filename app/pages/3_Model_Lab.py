"""Target/task confirmation, model selection, training and comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from components import charts
from components.tables import model_table

from agentic_ds.application.run_service import get_run_service
from agentic_ds.domain.enums import ModelStatus, RunStatus, TaskType
from agentic_ds.domain.schemas import AnalysisConfig, QualityReport

st.title("Model lab")
ingest = st.session_state.get("ingest")
df = st.session_state.get("working_df")
if ingest is None or df is None:
    st.info("Upload a dataset on the Home page first.")
    st.stop()
service = get_run_service()
orch = service.orchestrator
settings = service.settings

suggestions = orch.suggest_targets(df)
if suggestions:
    st.subheader("Target suggestions (heuristic, not certain)")
    st.dataframe(pd.DataFrame([{"column": s.column, "score": s.score,
                                "why": " ".join(s.reasons), "caution": " ".join(s.warnings)}
                               for s in suggestions]))
NONE = "(none - analysis only)"
options = [NONE, *df.columns]
default = options.index(suggestions[0].column) if suggestions else 0
target = st.selectbox("Target column", options, index=default)

task = TaskType.ANALYSIS_ONLY
if target != NONE:
    decision = orch.decide_task(df, target)
    (st.info if decision.supported else st.warning)(decision.reason)
    choices = [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION,
               TaskType.REGRESSION]
    idx = choices.index(decision.task_type) if decision.task_type in choices else 0
    task = st.selectbox("Task type (confirm or override)", choices, index=idx,
                        format_func=lambda t: t.value)
    if not decision.supported:
        st.stop()

with st.expander("Advanced settings"):
    excluded = st.multiselect("Excluded columns", [c for c in df.columns if c != target])
    test_size = st.slider("Test size", 0.1, 0.4, float(settings.default_test_size), 0.05)
    seed = st.number_input("Random seed", value=settings.random_seed, step=1)
    cv_folds = st.selectbox("Cross-validation folds on training data (0 = off)", [0, 3, 5])

draft = AnalysisConfig(target_column=None if target == NONE else target, task_type=task,
                       excluded_columns=excluded, test_size=test_size, random_seed=int(seed),
                       cv_folds=int(cv_folds))
recs = orch.recommend(df, draft)
selected: list[str] = []
confirmed = False
if recs:
    st.subheader("Models")
    st.caption(" ".join(f"**{r.name}**: {r.reason}" for r in recs))
    selected = st.multiselect("Models to train", [r.name for r in recs],
                              default=[r.name for r in recs])
    confirmed = st.checkbox("I confirm the target column and task type")

if st.button("Run analysis", disabled=bool(recs) and not confirmed):
    config = draft.model_copy(update={"selected_models": selected, "target_confirmed": confirmed})
    quality = st.session_state.get("quality") or QualityReport()
    with st.spinner("Running analysis..."):
        run = service.execute(ingest, df, config, quality, st.session_state["transformations"])
    st.session_state["run"] = run
    st.session_state.pop("insights", None)

run = st.session_state.get("run")
if run is not None:
    if run.status is not RunStatus.SUCCEEDED or run.result is None:
        st.error(f"Run failed ({run.error_code}): {run.error_message}")
        st.stop()
    result = run.result
    st.success(f"Run {run.run_id} finished.")
    for w in result.warnings:
        st.warning(w)
    if result.model_results:
        st.subheader("Model comparison")
        st.dataframe(model_table(result))
        st.write(f"Primary metric: **{result.primary_metric}**; best: **{result.best_model}**.")
        best = next((m for m in result.model_results
                     if m.model_name == result.best_model and m.status is ModelStatus.SUCCEEDED),
                    None)
        if best and "confusion_matrix" in best.metrics:
            cm = best.metrics["confusion_matrix"]
            st.pyplot(charts.confusion_matrix_figure(cm["labels"], cm["matrix"]))
        if result.feature_importance:
            st.plotly_chart(charts.importance_bar(result.feature_importance))
            st.caption(result.importance_note)