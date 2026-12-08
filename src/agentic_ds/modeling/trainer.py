"""Model training with per-model failure isolation and reproducible seeds."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from agentic_ds.config import get_logger
from agentic_ds.domain.enums import ModelStatus, TaskType
from agentic_ds.domain.exceptions import ModelingError
from agentic_ds.domain.schemas import AnalysisConfig, ModelRunResult
from agentic_ds.modeling.evaluation import (
    SKLEARN_SCORING,
    classification_metrics,
    finite,
    regression_metrics,
)
from agentic_ds.modeling.preprocessing import SplitData, build_preprocessor, prepare_data, split_data
from agentic_ds.planning.model_recommender import choose_primary_metric

logger = get_logger(__name__)

# name -> factory(task, seed); returning None means "not supported for this task".
MODEL_FACTORIES: dict[str, Callable[[TaskType, int], Any]] = {
    "logistic_regression": lambda t, s: (
        LogisticRegression(max_iter=1000, random_state=s) if t.is_classification else None),
    "ridge": lambda t, s: Ridge() if t is TaskType.REGRESSION else None,
    "random_forest": lambda t, s: (
        RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=1) if t.is_classification
        else RandomForestRegressor(n_estimators=200, random_state=s, n_jobs=1)),
    "gradient_boosting": lambda t, s: (
        GradientBoostingClassifier(random_state=s) if t.is_classification
        else GradientBoostingRegressor(random_state=s)),
    "hist_gradient_boosting": lambda t, s: (
        HistGradientBoostingClassifier(random_state=s) if t.is_classification
        else HistGradientBoostingRegressor(random_state=s)),
}


@dataclass
class TrainingOutput:
    results: list[ModelRunResult]
    pipelines: dict[str, Pipeline]
    X_test: pd.DataFrame
    y_test: pd.Series
    primary_metric: str
    warnings: list[str] = field(default_factory=list)


def _cv(pipe: Pipeline, split: SplitData, primary: str, task: TaskType, folds: int,
        seed: int) -> tuple[dict[str, Any], dict[str, str]]:
    """Cross-validation on TRAINING data only (never touches the test set)."""
    if folds < 2:
        return {}, {}
    try:
        if task.is_classification:
            folds = min(folds, int(split.y_train.value_counts().min()))
            if folds < 2:
                return {}, {"cv": "Skipped: smallest class too small for cross-validation."}
            cv: Any = StratifiedKFold(folds, shuffle=True, random_state=seed)
        else:
            cv = KFold(folds, shuffle=True, random_state=seed)
        scoring = SKLEARN_SCORING[primary]
        scores = cross_val_score(pipe, split.X_train, split.y_train, cv=cv, scoring=scoring)
    except ValueError as exc:
        return {}, {"cv": f"Skipped: {type(exc).__name__}."}
    if scoring.startswith("neg_"):
        scores = -scores
    return {"cv_primary_mean": finite(scores.mean()), "cv_primary_std": finite(scores.std())}, {}


def _fit_one(name: str, prepared: Any, split: SplitData, config: AnalysisConfig,
             primary: str) -> tuple[ModelRunResult, Pipeline | None]:
    factory = MODEL_FACTORIES.get(name)
    if factory is None:
        return ModelRunResult(model_name=name, status=ModelStatus.SKIPPED,
                              failure_code="unknown_model"), None
    estimator = factory(config.task_type, config.random_seed)
    if estimator is None:
        return ModelRunResult(model_name=name, status=ModelStatus.SKIPPED,
                              failure_code="unsupported_for_task"), None
    start = time.perf_counter()
    try:
        pipe = Pipeline([("preprocess", build_preprocessor(prepared.numeric, prepared.categorical)),
                         ("model", estimator)])
        pipe.fit(split.X_train, split.y_train)
        y_pred = pipe.predict(split.X_test)
        if config.task_type.is_classification:
            proba = pipe.predict_proba(split.X_test) if hasattr(pipe, "predict_proba") else None
            metrics, notes = classification_metrics(
                split.y_test, y_pred, pipe.named_steps["model"].classes_, proba)
        else:
            metrics, notes = regression_metrics(split.y_test, y_pred)
        cv_metrics, cv_notes = _cv(pipe, split, primary, config.task_type, config.cv_folds,
                                   config.random_seed)
        metrics.update(cv_metrics)
        notes.update(cv_notes)
        params = {k: v for k, v in estimator.get_params().items()
                  if isinstance(v, int | float | str | bool | type(None))}
        return ModelRunResult(model_name=name, status=ModelStatus.SUCCEEDED, metrics=metrics,
                              metric_notes=notes, parameters=params,
                              duration_seconds=round(time.perf_counter() - start, 4)), pipe
    except Exception as exc:  # noqa: BLE001 - deliberate isolation boundary
        logger.warning("model_failed model=%s error=%s", name, type(exc).__name__)
        return ModelRunResult(model_name=name, status=ModelStatus.FAILED,
                              failure_code="model_fit_failed",
                              warnings=[f"{name} failed ({type(exc).__name__})."],
                              duration_seconds=round(time.perf_counter() - start, 4)), None


def train_models(df: pd.DataFrame, config: AnalysisConfig) -> TrainingOutput:
    """Prepare, split, then fit every selected model; one failure never stops the rest."""
    if config.task_type is TaskType.ANALYSIS_ONLY:
        raise ModelingError("Analysis-only runs do not train models.")
    if not config.selected_models:
        raise ModelingError("No models selected.")
    prepared = prepare_data(df, config)
    split = split_data(prepared.X, prepared.y, config)
    min_pct = None
    if config.task_type.is_classification:
        min_pct = float(split.y_train.value_counts(normalize=True).min() * 100)
    primary = choose_primary_metric(config.task_type, min_pct)

    results: list[ModelRunResult] = []
    pipelines: dict[str, Pipeline] = {}
    for name in config.selected_models:
        result, pipe = _fit_one(name, prepared, split, config, primary)
        results.append(result)
        if pipe is not None:
            pipelines[name] = pipe
    warnings = [*prepared.warnings, *split.warnings,
                "Models are ranked on the held-out test metric; treat the ranking as indicative."]
    return TrainingOutput(results, pipelines, split.X_test, split.y_test, primary, warnings)