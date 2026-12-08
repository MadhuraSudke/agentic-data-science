"""Leakage-safe data preparation: split first, fit learned transforms on train only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from agentic_ds.domain.enums import TaskType
from agentic_ds.domain.exceptions import ModelingError
from agentic_ds.domain.schemas import AnalysisConfig

MIN_ROWS = 20


@dataclass
class PreparedData:
    X: pd.DataFrame
    y: pd.Series
    numeric: list[str]
    categorical: list[str]
    dropped_missing_target: int
    warnings: list[str] = field(default_factory=list)


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    stratified: bool
    warnings: list[str] = field(default_factory=list)


def prepare_data(df: pd.DataFrame, config: AnalysisConfig) -> PreparedData:
    """Separate X and y. Only rows with a missing target are removed (count recorded).

    The source DataFrame is never mutated. No learned transformation happens here.
    """
    target = config.target_column
    if target is None or target not in df.columns:
        raise ModelingError("The target column is not set or not present in the data.")
    y_all = df[target]
    if config.task_type is TaskType.REGRESSION:
        y_all = pd.to_numeric(y_all, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = y_all.notna()
    dropped = int((~keep).sum())
    data, y = df.loc[keep], y_all.loc[keep]
    if len(data) < MIN_ROWS:
        raise ModelingError(f"Only {len(data)} usable rows; at least {MIN_ROWS} are required.")
    if config.task_type.is_classification and y.nunique() < 2:
        raise ModelingError("The target has only one class after removing missing values.")

    warns: list[str] = []
    if dropped:
        warns.append(f"Removed {dropped} row(s) with a missing/invalid target.")
    excluded = set(config.excluded_columns) | {target}
    numeric: list[str] = []
    categorical: list[str] = []
    X = data[[c for c in data.columns if c not in excluded]].copy()
    for col in list(X.columns):
        s = X[col]
        if is_datetime64_any_dtype(s):
            warns.append(f"Datetime column '{col}' was excluded from features.")
            X = X.drop(columns=[col])
        elif is_bool_dtype(s) or not is_numeric_dtype(s):
            categorical.append(col)
            X[col] = s.astype("object").where(s.notna(), np.nan)
        else:
            numeric.append(col)
            X[col] = s.astype("float64").replace([np.inf, -np.inf], np.nan)
    if X.shape[1] == 0:
        raise ModelingError("No usable feature columns remain.")
    assert target not in X.columns  # leakage guard
    return PreparedData(X=X, y=y, numeric=numeric, categorical=categorical,
                        dropped_missing_target=dropped, warnings=warns)


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Imputation, scaling and encoding. Fitted ONLY inside a training pipeline."""
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                  ("scaler", StandardScaler())]), numeric),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                      ("encoder", OneHotEncoder(handle_unknown="ignore",
                                                                sparse_output=False))]),
             categorical),
        ],
        remainder="drop",
    )


def split_data(X: pd.DataFrame, y: pd.Series, config: AnalysisConfig) -> SplitData:
    """Train/test split before any fitting; stratify only when valid."""
    warns: list[str] = []
    stratify = None
    if config.task_type.is_classification:
        n_classes = int(y.nunique())
        n_test = int(np.ceil(len(y) * config.test_size))
        if y.value_counts().min() >= 2 and n_test >= n_classes and len(y) - n_test >= n_classes:
            stratify = y
        else:
            warns.append("Stratified split skipped: a class is too small. Using a random split; "
                         "metrics for small classes are unreliable.")
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=config.test_size, random_state=config.random_seed, stratify=stratify)
    except ValueError as exc:
        raise ModelingError(f"Train/test split failed: {exc}") from exc
    if config.task_type.is_classification and y_tr.nunique() < 2:
        raise ModelingError("The training split contains only one class; add more data.")
    return SplitData(X_tr, X_te, y_tr, y_te, stratify is not None, warns)