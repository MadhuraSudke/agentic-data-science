import numpy as np
import pandas as pd
import pytest

from agentic_ds.analysis.correlations import analyze_correlation
from agentic_ds.analysis.eda import analyze_class_balance, run_eda
from agentic_ds.analysis.statistics import describe_numeric
from agentic_ds.ingestion.profiler import profile_dataset
from tests.fixtures.synthetic import make_binary_dataset


def test_numeric_summary_matches_pandas_reference():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0, np.nan, np.inf])
    out = describe_numeric(s, "v")
    ref = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    assert out.count == 5
    assert out.mean == pytest.approx(ref.mean())
    assert out.median == pytest.approx(ref.median())
    assert out.outlier_count == 1


def test_empty_column_is_safe():
    assert describe_numeric(pd.Series([np.nan, np.nan]), "v").count == 0


def test_correlation_requires_two_eligible_columns():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1, 1, 1]})
    assert analyze_correlation(df, ["a", "b"]) is None


def test_class_balance_lists_all_classes():
    cb = analyze_class_balance(pd.DataFrame({"y": ["a"] * 9 + ["b"]}), "y")
    assert set(cb.classes) == {"a", "b"} and cb.is_imbalanced


def test_eda_runs_without_target():
    df = make_binary_dataset()
    eda = run_eda(df, profile_dataset(df, "f.csv"))
    assert eda.class_balance is None and eda.duplicates.count == 3