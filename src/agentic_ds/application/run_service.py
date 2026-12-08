"""Run lifecycle: execute, persist metadata, export artifacts, delete."""

from __future__ import annotations

import uuid
from functools import lru_cache

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from agentic_ds.application.orchestrator import AnalysisOrchestrator, IngestResult
from agentic_ds.config import Settings, get_logger, get_settings
from agentic_ds.domain.enums import RunStatus
from agentic_ds.domain.exceptions import AgenticDSError
from agentic_ds.domain.schemas import (
    AIInsightReport,
    AnalysisConfig,
    AnalysisRun,
    ArtifactRecord,
    QualityReport,
    RunSummary,
    TransformationRecord,
    utcnow,
)
from agentic_ds.infrastructure.artifact_store import ArtifactStore
from agentic_ds.infrastructure.database import create_db_engine, init_db
from agentic_ds.infrastructure.repositories import RunRepository, SqlRunRepository
from agentic_ds.reports import exporters
from agentic_ds.reports.report_builder import build_report

logger = get_logger(__name__)


class RunService:
    """Application service used by the Streamlit pages."""

    def __init__(self, settings: Settings, repository: RunRepository | None,
                 artifacts: ArtifactStore | None) -> None:
        self.settings = settings
        self.orchestrator = AnalysisOrchestrator(settings)
        self.repository = repository
        self.artifacts = artifacts

    @classmethod
    def from_settings(cls, settings: Settings) -> RunService:
        """Blank DATABASE_URL means stateless mode (no persistence)."""
        if not settings.database_url:
            return cls(settings, None, None)
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        return cls(settings, SqlRunRepository(engine), ArtifactStore(settings.artifact_dir))

    def execute(self, ingest: IngestResult, df: pd.DataFrame, config: AnalysisConfig,
                quality: QualityReport, transformations: list[TransformationRecord]) -> AnalysisRun:
        """Run the analysis; failures become a FAILED run with a safe code, not an exception."""
        run = AnalysisRun(run_id=str(uuid.uuid4()), dataset_id=ingest.profile.dataset_id,
                          status=RunStatus.RUNNING, started_at=utcnow())
        self._persist("create", lambda r: (r.save_dataset(ingest.profile, ingest.meta),
                                           r.create_run(run.run_id, run.dataset_id, config)))
        try:
            run.result = self.orchestrator.run_analysis(df, ingest.profile, config, quality,
                                                        transformations)
            run.status = RunStatus.SUCCEEDED
        except AgenticDSError as exc:
            run.status, run.error_code, run.error_message = RunStatus.FAILED, exc.code, str(exc)
        except Exception:  # noqa: BLE001 - top-level boundary; traceback stays in local logs
            logger.exception("run_failed run_id=%s", run.run_id)
            run.status, run.error_code = RunStatus.FAILED, "unexpected_error"
            run.error_message = "An unexpected error occurred. See the local application log."
        run.finished_at = utcnow()
        self._persist("finish", lambda r: r.finish_run(run))
        return run

    def save_insight(self, run: AnalysisRun, report: AIInsightReport) -> None:
        self._persist("insight", lambda r: r.save_insight(run.run_id, report))

    def save_report_artifacts(self, run: AnalysisRun,
                              insights: AIInsightReport | None) -> list[ArtifactRecord]:
        """Write HTML/Markdown/JSON/CSV exports to the artifact store (local mode only)."""
        if self.artifacts is None or self.repository is None:
            return []
        report = build_report(run, insights)
        files = [
            ("report_html", "html", "text/html", exporters.to_html(report)),
            ("report_markdown", "md", "text/markdown", exporters.to_markdown(report)),
            ("report_json", "json", "application/json", exporters.to_json(report)),
            ("model_comparison_csv", "csv", "text/csv", exporters.model_comparison_csv(report)),
        ]
        records = [self.artifacts.save(run.run_id, kind, ext, text.encode("utf-8"), ctype)
                   for kind, ext, ctype, text in files]
        for rec in records:
            self._persist("artifact", lambda r, rec=rec: r.save_artifact(run.run_id, rec))
        return records

    def list_runs(self, limit: int = 50) -> list[RunSummary]:
        return self.repository.list_runs(limit) if self.repository else []

    def delete_run(self, run_id: str) -> None:
        """Delete run metadata and its artifact files."""
        if self.repository:
            self.repository.delete_run(run_id)
        if self.artifacts:
            self.artifacts.delete_run(run_id)

    def _persist(self, label: str, action) -> None:  # type: ignore[no-untyped-def]
        if self.repository is None:
            return
        try:
            action(self.repository)
        except SQLAlchemyError as exc:
            logger.warning("persist_failed step=%s error=%s", label, type(exc).__name__)


@lru_cache(maxsize=1)
def get_run_service() -> RunService:
    """Process-wide service instance for the Streamlit app."""
    return RunService.from_settings(get_settings())