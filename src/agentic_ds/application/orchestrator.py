"""Transparent Python orchestrator: enforces workflow order and confirmed settings."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata

import pandas as pd

from agentic_ds.analysis.eda import run_eda
from agentic_ds.config import Settings, get_logger
from agentic_ds.domain.enums import TaskType
from agentic_ds.domain.exceptions import ModelingError
from agentic_ds.domain.schemas import (
    AnalysisConfig,
    AnalysisResult,
    CleaningPlan,
    DatasetProfile,
    EDAReport,
    ModelRecommendation,
    QualityReport,
    TargetSuggestion,
    TaskDecision,
    TransformationRecord,
)
from agentic_ds.ingestion.csv_loader import UploadMeta, load_csv
from agentic_ds.ingestion.profiler import profile_dataset
from agentic_ds.modeling.evaluation import select_best
from agentic_ds.modeling.explainability import METHOD_NOTE, permutation_feature_importance
from agentic_ds.modeling.trainer import train_models
from agentic_ds.planning.model_recommender import recommend_models
from agentic_ds.planning.target_detection import suggest_targets
from agentic_ds.planning.task_detection import infer_task
from agentic_ds.quality.checks import run_quality_checks
from agentic_ds.quality.cleaning import apply_cleaning_plan, propose_cleaning_plan

logger = get_logger(__name__)


@dataclass
class IngestResult:
    df: pd.DataFrame
    profile: DatasetProfile
    meta: UploadMeta


def _versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "scikit-learn"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "unknown"
    return out


class AnalysisOrchestrator:
    """Use-case layer between the UI and the domain modules."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ingest(self, data: bytes, filename: str) -> IngestResult:
        df, meta = load_csv(data, filename, self.settings)
        return IngestResult(df, profile_dataset(df, meta.display_name), meta)

    def assess_quality(self, df: pd.DataFrame, profile: DatasetProfile,
                       target: str | None = None) -> tuple[QualityReport, CleaningPlan]:
        report = run_quality_checks(df, profile, target)
        return report, propose_cleaning_plan(df, profile, report)

    def apply_cleaning(self, df: pd.DataFrame, plan: CleaningPlan
                       ) -> tuple[pd.DataFrame, list[TransformationRecord]]:
        return apply_cleaning_plan(df, plan)

    def explore(self, df: pd.DataFrame, target: str | None = None) -> EDAReport:
        profile = profile_dataset(df, "working")
        return run_eda(df, profile, target, self.settings.random_seed)

    def suggest_targets(self, df: pd.DataFrame) -> list[TargetSuggestion]:
        return suggest_targets(df, profile_dataset(df, "working"))

    def decide_task(self, df: pd.DataFrame, target: str) -> TaskDecision:
        return infer_task(df, target)

    def recommend(self, df: pd.DataFrame, config: AnalysisConfig) -> list[ModelRecommendation]:
        excluded = set(config.excluded_columns) | {config.target_column}
        n_features = sum(1 for c in df.columns if c not in excluded)
        min_pct = None
        if config.task_type.is_classification and config.target_column in df.columns:
            shares = df[config.target_column].dropna().value_counts(normalize=True)
            min_pct = float(shares.min() * 100) if len(shares) else None
        return recommend_models(config.task_type, len(df), n_features, min_pct)

    def run_analysis(self, df: pd.DataFrame, profile: DatasetProfile, config: AnalysisConfig,
                     quality: QualityReport, transformations: list[TransformationRecord]
                     ) -> AnalysisResult:
        """EDA always; training only for a user-confirmed target and supported task."""
        working = profile_dataset(df, profile.filename, dataset_id=profile.dataset_id,
                                  profiled_at=profile.profiled_at)
        eda = run_eda(df, working, config.target_column, config.random_seed)
        warnings: list[str] = []
        results, best, primary, importance, note = [], None, None, [], None

        if config.task_type is not TaskType.ANALYSIS_ONLY:
            if config.target_column is None or not config.target_confirmed:
                raise ModelingError("Select and confirm the target before training.")
            if not config.selected_models:
                config = config.model_copy(update={
                    "selected_models": [r.name for r in self.recommend(df, config)]})
            out = train_models(df, config)
            results, primary, warnings = out.results, out.primary_metric, list(out.warnings)
            best = select_best(results, primary)
            if best is not None:
                try:
                    importance = permutation_feature_importance(
                        out.pipelines[best], out.X_test, out.y_test, primary,
                        seed=config.random_seed)
                    note = METHOD_NOTE
                except Exception as exc:  # noqa: BLE001 - optional enrichment boundary
                    logger.warning("importance_failed error=%s", type(exc).__name__)
                    warnings.append("Feature importance was unavailable for the best model.")
        return AnalysisResult(
            dataset=profile, quality=quality, transformations=transformations, eda=eda,
            config=config, model_results=results, primary_metric=primary, best_model=best,
            feature_importance=importance, importance_note=note, warnings=warnings,
            package_versions=_versions())