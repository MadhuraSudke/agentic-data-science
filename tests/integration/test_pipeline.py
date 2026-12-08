from agentic_ds.application.run_service import RunService
from agentic_ds.config import Settings
from agentic_ds.domain.enums import RunStatus, TaskType
from agentic_ds.domain.exceptions import ModelingError
from agentic_ds.domain.schemas import AnalysisConfig
from agentic_ds.reports import exporters
from agentic_ds.reports.report_builder import build_report
from tests.fixtures.synthetic import make_binary_dataset


def _service(tmp_path):
    return RunService.from_settings(Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}", artifact_dir=tmp_path / "art"))


def _csv_bytes() -> bytes:
    return make_binary_dataset().to_csv(index=False).encode()


def test_csv_to_report_to_history_and_deletion(tmp_path):
    svc = _service(tmp_path)
    orch = svc.orchestrator
    ingest = orch.ingest(_csv_bytes(), "demo.csv")
    quality, _ = orch.assess_quality(ingest.df, ingest.profile, "churned")
    cfg = AnalysisConfig(target_column="churned", target_confirmed=True,
                         task_type=TaskType.BINARY_CLASSIFICATION,
                         excluded_columns=["customer_id"])
    run = svc.execute(ingest, ingest.df, cfg, quality, [])
    assert run.status is RunStatus.SUCCEEDED and run.result.best_model
    assert run.result.feature_importance

    report = build_report(run)
    assert "Model comparison" in exporters.to_markdown(report)
    assert "<script" not in exporters.to_html(report)
    saved = svc.save_report_artifacts(run, None)
    assert len(saved) == 4 and len(svc.list_runs()) == 1

    svc.delete_run(run.run_id)
    assert svc.list_runs() == []


def test_unconfirmed_target_blocks_training(tmp_path):
    svc = _service(tmp_path)
    ingest = svc.orchestrator.ingest(_csv_bytes(), "demo.csv")
    cfg = AnalysisConfig(target_column="churned", task_type=TaskType.BINARY_CLASSIFICATION)
    run = svc.execute(ingest, ingest.df, cfg, svc.orchestrator.assess_quality(
        ingest.df, ingest.profile)[0], [])
    assert run.status is RunStatus.FAILED and run.error_code == ModelingError.code


def test_analysis_only_works_without_target(tmp_path):
    svc = _service(tmp_path)
    ingest = svc.orchestrator.ingest(_csv_bytes(), "demo.csv")
    run = svc.execute(ingest, ingest.df, AnalysisConfig(), svc.orchestrator.assess_quality(
        ingest.df, ingest.profile)[0], [])
    assert run.status is RunStatus.SUCCEEDED and run.result.model_results == []