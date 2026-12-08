"""Chart builders. Every chart is labelled and built from computed values only."""

from __future__ import annotations

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.figure import Figure

from agentic_ds.domain.schemas import (
    CategoricalSummary,
    CorrelationSummary,
    EDAReport,
    FeatureImportance,
    NumericSummary,
)


def missing_bar(eda: EDAReport) -> go.Figure:
    rows = [m for m in eda.missing if m.count > 0]
    fig = px.bar(x=[m.column for m in rows], y=[m.percent for m in rows],
                 labels={"x": "Column", "y": "Missing (%)"}, title="Missing values by column")
    return fig


def histogram(s: NumericSummary) -> go.Figure:
    mids = [(a + b) / 2 for a, b in zip(s.hist_edges[:-1], s.hist_edges[1:], strict=False)]
    return px.bar(x=mids, y=s.hist_counts, labels={"x": s.column, "y": "Count"},
                  title=f"Distribution of {s.column} (20 bins)")


def category_bar(s: CategoricalSummary) -> go.Figure:
    note = " (top 20 shown)" if s.truncated else ""
    return px.bar(x=list(s.frequencies), y=list(s.frequencies.values()),
                  labels={"x": s.column, "y": "Count"}, title=f"{s.column}{note}")


def correlation_heatmap(c: CorrelationSummary) -> go.Figure:
    fig = px.imshow(c.matrix, x=c.columns, y=c.columns, zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r",
                    title=f"{c.method.title()} correlation")
    return fig


def importance_bar(items: list[FeatureImportance]) -> go.Figure:
    rows = list(reversed(items))
    return px.bar(x=[r.importance_mean for r in rows], y=[r.feature for r in rows],
                  orientation="h", labels={"x": "Mean metric drop", "y": "Feature"},
                  title="Permutation importance (held-out)")


def confusion_matrix_figure(labels: list[str], matrix: list[list[int]]) -> Figure:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center")
    fig.tight_layout()
    return fig