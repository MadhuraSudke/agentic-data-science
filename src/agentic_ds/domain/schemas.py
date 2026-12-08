"""Typed contracts shared across layers (document 02 §6, document 04 Part B)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from agentic_ds.domain.enums import (
    InferredType,
    ModelStatus,
    RunStatus,
    Severity,
    TaskType,
    ValidationStatus,
)


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp (storage is always UTC)."""
    return datetime.now(UTC)


class Finding(BaseModel):
    code: str
    severity: Severity
    message: str
    column: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ColumnProfile(BaseModel):
    name: str
    inferred_type: InferredType
    pandas_dtype: str
    non_null_count: int
    missing_count: int
    missing_percent: float
    unique_count: int
    unique_ratio: float
    sample_values: list[str] = Field(default_factory=list)
    is_candidate_id: bool = False
    is_constant: bool = False
    warnings: list[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    dataset_id: str
    filename: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    warnings: list[Finding] = Field(default_factory=list)
    profiled_at: datetime = Field(default_factory=utcnow)


class QualityReport(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class TransformationRecord(BaseModel):
    step: int
    column: str | None = None
    operation: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    rows_affected: int = 0
    values_affected: int = 0
    reason: str = ""
    approved_by_user: bool = False
    timestamp: datetime = Field(default_factory=utcnow)


class CleaningPlan(BaseModel):
    steps: list[TransformationRecord] = Field(default_factory=list)


class ColumnMissing(BaseModel):
    column: str
    count: int
    percent: float


class DuplicateSummary(BaseModel):
    count: int
    percent: float


class NumericSummary(BaseModel):
    column: str
    count: int
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    q25: float | None = None
    q75: float | None = None
    skewness: float | None = None
    outlier_count: int = 0
    outlier_percent: float = 0.0
    hist_counts: list[int] = Field(default_factory=list)
    hist_edges: list[float] = Field(default_factory=list)


class CategoricalSummary(BaseModel):
    column: str
    unique_count: int
    top_value: str | None = None
    top_percent: float | None = None
    frequencies: dict[str, int] = Field(default_factory=dict)
    truncated: bool = False


class CorrelationSummary(BaseModel):
    method: str
    columns: list[str]
    matrix: list[list[float | None]]
    note: str


class ClassBalance(BaseModel):
    classes: dict[str, int]
    percentages: dict[str, float]
    min_class_percent: float
    is_imbalanced: bool


class EDAReport(BaseModel):
    missing: list[ColumnMissing] = Field(default_factory=list)
    duplicates: DuplicateSummary = Field(default_factory=lambda: DuplicateSummary(count=0, percent=0.0))
    numeric: list[NumericSummary] = Field(default_factory=list)
    categorical: list[CategoricalSummary] = Field(default_factory=list)
    correlation: CorrelationSummary | None = None
    class_balance: ClassBalance | None = None
    notes: list[str] = Field(default_factory=list)


class TargetSuggestion(BaseModel):
    column: str
    score: float
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class TaskDecision(BaseModel):
    task_type: TaskType
    supported: bool
    reason: str
    class_count: int | None = None


class ModelRecommendation(BaseModel):
    name: str
    reason: str


class AnalysisConfig(BaseModel):
    target_column: str | None = None
    target_confirmed: bool = False
    task_type: TaskType = TaskType.ANALYSIS_ONLY
    excluded_columns: list[str] = Field(default_factory=list)
    test_size: float = Field(0.2, gt=0.0, lt=0.5)
    random_seed: int = 42
    selected_models: list[str] = Field(default_factory=list)
    cv_folds: int = Field(0, ge=0, le=10)


class ModelRunResult(BaseModel):
    model_name: str
    status: ModelStatus
    metrics: dict[str, Any] = Field(default_factory=dict)
    metric_notes: dict[str, str] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float | None = None
    failure_code: str | None = None
    warnings: list[str] = Field(default_factory=list)


class FeatureImportance(BaseModel):
    feature: str
    importance_mean: float
    importance_std: float


class AnalysisResult(BaseModel):
    dataset: DatasetProfile
    quality: QualityReport
    transformations: list[TransformationRecord] = Field(default_factory=list)
    eda: EDAReport
    config: AnalysisConfig
    model_results: list[ModelRunResult] = Field(default_factory=list)
    primary_metric: str | None = None
    best_model: str | None = None
    feature_importance: list[FeatureImportance] = Field(default_factory=list)
    importance_note: str | None = None
    warnings: list[str] = Field(default_factory=list)
    package_versions: dict[str, str] = Field(default_factory=dict)


class AnalysisRun(BaseModel):
    run_id: str
    dataset_id: str
    status: RunStatus = RunStatus.QUEUED
    created_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None
    result: AnalysisResult | None = None


class RunSummary(BaseModel):
    run_id: str
    dataset_name: str
    status: str
    target_column: str | None
    task_type: str
    created_at: datetime


class Fact(BaseModel):
    """One verified, computed fact that may be shown to an LLM."""

    id: str
    label: str
    value: float | int | str


class AIInsightReport(BaseModel):
    executive_summary: str = ""
    data_quality_insights: list[str] = Field(default_factory=list)
    eda_insights: list[str] = Field(default_factory=list)
    model_comparison_interpretation: str = ""
    important_features: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    supporting_fact_ids: list[str] = Field(default_factory=list)
    provider: str = "none"
    model: str | None = None
    prompt_version: str = ""
    generated_at: datetime = Field(default_factory=utcnow)
    validation_status: ValidationStatus = ValidationStatus.UNAVAILABLE
    message: str | None = None


class ArtifactRecord(BaseModel):
    artifact_type: str
    storage_uri: str
    content_type: str
    size_bytes: int
    sha256: str