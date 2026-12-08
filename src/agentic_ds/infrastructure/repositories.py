"""Repository interface and SQLAlchemy implementation (SQLite or PostgreSQL)."""

from __future__ import annotations

from typing import Any, Protocol

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import sessionmaker

from agentic_ds.domain.schemas import (
    AIInsightReport,
    AnalysisConfig,
    AnalysisRun,
    ArtifactRecord,
    DatasetProfile,
    RunSummary,
)
from agentic_ds.infrastructure.database import (
    AIInsightRow,
    AnalysisRunRow,
    AppEventRow,
    ArtifactRow,
    ColumnProfileRow,
    DatasetRow,
    ModelResultRow,
    QualityFindingRow,
    TransformationRow,
)
from agentic_ds.ingestion.csv_loader import UploadMeta

_RUN_CHILDREN = (QualityFindingRow, TransformationRow, ModelResultRow, AIInsightRow,
                 ArtifactRow, AppEventRow)


class RunRepository(Protocol):
    def save_dataset(self, profile: DatasetProfile, meta: UploadMeta) -> None: ...
    def create_run(self, run_id: str, dataset_id: str, config: AnalysisConfig) -> None: ...
    def finish_run(self, run: AnalysisRun) -> None: ...
    def save_insight(self, run_id: str, report: AIInsightReport) -> None: ...
    def save_artifact(self, run_id: str, record: ArtifactRecord) -> None: ...
    def log_event(self, run_id: str | None, event_type: str, details: dict[str, Any]) -> None: ...
    def list_runs(self, limit: int = 50) -> list[RunSummary]: ...
    def delete_run(self, run_id: str) -> None: ...


class SqlRunRepository:
    """Parameterised SQLAlchemy access; stores metadata only, never raw rows."""

    def __init__(self, engine: Engine) -> None:
        self._sessions = sessionmaker(engine, expire_on_commit=False)

    def save_dataset(self, profile: DatasetProfile, meta: UploadMeta) -> None:
        with self._sessions.begin() as s:
            s.merge(DatasetRow(
                id=profile.dataset_id, display_name=meta.display_name,
                content_sha256=meta.content_sha256, row_count=profile.row_count,
                column_count=profile.column_count, file_size_bytes=meta.file_size_bytes,
                schema_json=profile.model_dump(mode="json")))
            s.execute(delete(ColumnProfileRow).where(ColumnProfileRow.dataset_id == profile.dataset_id))
            skip = {"name", "inferred_type", "pandas_dtype", "missing_count", "unique_count"}
            s.add_all([ColumnProfileRow(
                dataset_id=profile.dataset_id, column_name=c.name,
                inferred_type=c.inferred_type.value, pandas_dtype=c.pandas_dtype,
                missing_count=c.missing_count, unique_count=c.unique_count,
                profile_json=c.model_dump(mode="json", exclude=skip)) for c in profile.columns])

    def create_run(self, run_id: str, dataset_id: str, config: AnalysisConfig) -> None:
        from agentic_ds.domain.schemas import utcnow
        with self._sessions.begin() as s:
            s.add(AnalysisRunRow(
                id=run_id, dataset_id=dataset_id, status="running",
                target_column=config.target_column, task_type=config.task_type.value,
                config_json=config.model_dump(mode="json"), random_seed=config.random_seed,
                started_at=utcnow()))

    def finish_run(self, run: AnalysisRun) -> None:
        with self._sessions.begin() as s:
            row = s.get(AnalysisRunRow, run.run_id)
            if row is None:
                return
            row.status = run.status.value
            row.finished_at = run.finished_at
            row.error_code = run.error_code
            res = run.result
            if res is None:
                return
            row.config_json = res.config.model_dump(mode="json")
            s.add_all([QualityFindingRow(
                run_id=run.run_id, code=f.code, severity=f.severity.value, column_name=f.column,
                message=f.message, details_json=f.details) for f in res.quality.findings])
            s.add_all([TransformationRow(
                run_id=run.run_id, step_order=t.step, column_name=t.column, operation=t.operation,
                parameters_json=t.parameters, affected_rows=t.rows_affected,
                approved_by_user=t.approved_by_user) for t in res.transformations])
            s.add_all([ModelResultRow(
                run_id=run.run_id, model_name=m.model_name, status=m.status.value,
                metrics_json=m.metrics, parameters_json=m.parameters,
                duration_seconds=m.duration_seconds, failure_code=m.failure_code)
                for m in res.model_results])

    def save_insight(self, run_id: str, report: AIInsightReport) -> None:
        with self._sessions.begin() as s:
            s.add(AIInsightRow(
                run_id=run_id, provider=report.provider, model_name=report.model,
                prompt_version=report.prompt_version, output_json=report.model_dump(mode="json"),
                validation_status=report.validation_status.value))

    def save_artifact(self, run_id: str, record: ArtifactRecord) -> None:
        with self._sessions.begin() as s:
            s.add(ArtifactRow(run_id=run_id, **record.model_dump()))

    def log_event(self, run_id: str | None, event_type: str, details: dict[str, Any]) -> None:
        with self._sessions.begin() as s:
            s.add(AppEventRow(run_id=run_id, event_type=event_type, details_json=details))

    def list_runs(self, limit: int = 50) -> list[RunSummary]:
        stmt = (select(AnalysisRunRow, DatasetRow.display_name)
                .join(DatasetRow, DatasetRow.id == AnalysisRunRow.dataset_id)
                .order_by(AnalysisRunRow.created_at.desc()).limit(limit))
        with self._sessions() as s:
            return [RunSummary(run_id=r.id, dataset_name=name, status=r.status,
                               target_column=r.target_column, task_type=r.task_type,
                               created_at=r.created_at) for r, name in s.execute(stmt).all()]

    def delete_run(self, run_id: str) -> None:
        with self._sessions.begin() as s:
            for model in _RUN_CHILDREN:
                s.execute(delete(model).where(model.run_id == run_id))
            s.execute(delete(AnalysisRunRow).where(AnalysisRunRow.id == run_id))