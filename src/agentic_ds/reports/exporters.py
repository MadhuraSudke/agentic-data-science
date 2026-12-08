"""Markdown, HTML, JSON and CSV exporters (PDF deferred)."""

from __future__ import annotations

import html
from dataclasses import dataclass, field

import pandas as pd

from agentic_ds.reports.report_builder import ReportData, model_comparison_rows


@dataclass
class _Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)


def _fmt(v: object) -> str:
    if v is None:
        return "-"
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _sections(r: ReportData) -> list[_Section]:
    res = r.result
    ds = res.dataset
    out = [_Section("Dataset", [f"File: {ds.filename}. {ds.row_count} rows x {ds.column_count} columns."])]
    q = _Section("Data quality findings",
                 bullets=[f"[{f.severity.value}] {f.column or 'dataset'}: {f.message}"
                          for f in res.quality.findings] or ["No findings."])
    out.append(q)
    out.append(_Section("Applied transformations",
                        bullets=[f"Step {t.step}: {t.operation} on {t.column or 'dataset'} "
                                 f"({t.reason})" for t in res.transformations]
                        or ["None applied; the original data was used."]))
    eda = _Section("EDA highlights", [
        f"Duplicate rows: {res.eda.duplicates.count} ({res.eda.duplicates.percent:.2f}%).",
        *res.eda.notes])
    if res.eda.class_balance:
        eda.bullets = [f"Class {k}: {v} ({res.eda.class_balance.percentages[k]:.2f}%)"
                       for k, v in res.eda.class_balance.classes.items()]
    out.append(eda)
    if res.model_results:
        rows = model_comparison_rows(res)
        cols = list(dict.fromkeys(k for row in rows for k in row))
        out.append(_Section(
            "Model comparison",
            [f"Target: {res.config.target_column}; task: {res.config.task_type.value}; "
             f"primary metric: {res.primary_metric}; best: {res.best_model or 'n/a'}.",
             *res.warnings],
            header=cols, rows=[[_fmt(row.get(c)) for c in cols] for row in rows]))
    if res.feature_importance:
        out.append(_Section("Feature importance",
                            [res.importance_note or ""],
                            header=["feature", "mean", "std"],
                            rows=[[i.feature, _fmt(i.importance_mean), _fmt(i.importance_std)]
                                  for i in res.feature_importance]))
    ins = r.insights
    if ins is not None:
        body = _Section(f"AI insights ({ins.provider}/{ins.model or 'n/a'}, {ins.validation_status.value})")
        if ins.message:
            body.paragraphs.append(ins.message)
        if ins.executive_summary:
            body.paragraphs += [ins.executive_summary, ins.model_comparison_interpretation]
            body.bullets = [*ins.data_quality_insights, *ins.eda_insights, *ins.important_features,
                            *ins.recommended_next_steps]
            body.paragraphs.append("Supporting facts: " + ", ".join(ins.supporting_fact_ids))
        out.append(body)
    out.append(_Section("Limitations and reproducibility", bullets=[
        *r.limitations,
        f"Random seed: {res.config.random_seed}; test size: {res.config.test_size}.",
        "Packages: " + ", ".join(f"{k} {v}" for k, v in res.package_versions.items())]))
    return out


def to_json(report: ReportData) -> str:
    return report.model_dump_json(indent=2)


def to_markdown(report: ReportData) -> str:
    lines = ["# Agentic Data Science report", f"Run: {report.run_id}", ""]
    for s in _sections(report):
        lines += [f"## {s.title}", ""]
        lines += [p for p in s.paragraphs if p] + [""] * bool(s.paragraphs)
        lines += [f"- {b}" for b in s.bullets] + [""] * bool(s.bullets)
        if s.header:
            esc = lambda v: v.replace("|", "\\|")  # noqa: E731
            lines.append("| " + " | ".join(esc(h) for h in s.header) + " |")
            lines.append("|" + "---|" * len(s.header))
            lines += ["| " + " | ".join(esc(c) for c in row) + " |" for row in s.rows]
            lines.append("")
    return "\n".join(lines)


def to_html(report: ReportData) -> str:
    e = html.escape
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>Report</title>",
             "<style>body{font-family:sans-serif;max-width:60rem;margin:2rem auto}"
             "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px}</style>",
             f"</head><body><h1>Agentic Data Science report</h1><p>Run: {e(report.run_id)}</p>"]
    for s in _sections(report):
        parts.append(f"<h2>{e(s.title)}</h2>")
        parts += [f"<p>{e(p)}</p>" for p in s.paragraphs if p]
        if s.bullets:
            parts.append("<ul>" + "".join(f"<li>{e(b)}</li>" for b in s.bullets) + "</ul>")
        if s.header:
            parts.append("<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in s.header) + "</tr>")
            parts += ["<tr>" + "".join(f"<td>{e(c)}</td>" for c in row) + "</tr>" for row in s.rows]
            parts.append("</table>")
    parts.append("</body></html>")
    return "".join(parts)


def model_comparison_csv(report: ReportData) -> str:
    return pd.DataFrame(model_comparison_rows(report.result)).to_csv(index=False)