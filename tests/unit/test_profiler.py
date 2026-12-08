import pandas as pd
from pandas.testing import assert_frame_equal

from agentic_ds.domain.enums import InferredType
from agentic_ds.ingestion.profiler import profile_dataset
from tests.fixtures.synthetic import make_binary_dataset


def test_profile_is_deterministic_and_non_mutating():
    df = make_binary_dataset()
    before = df.copy()
    a = profile_dataset(df, "f.csv")
    b = profile_dataset(df, "f.csv", profiled_at=a.profiled_at)
    assert a == b
    assert_frame_equal(df, before)


def test_column_flags():
    p = {c.name: c for c in profile_dataset(make_binary_dataset(), "f.csv").columns}
    assert p["customer_id"].is_candidate_id and p["customer_id"].sample_values == []
    assert p["constant_col"].is_constant
    assert p["all_null"].inferred_type is InferredType.UNKNOWN
    assert p["monthly_spend"].missing_count == 8


def test_numeric_text_detected():
    df = pd.DataFrame({"v": ["1.5", "2", " ", "4"] * 5})
    col = profile_dataset(df, "f.csv").columns[0]
    assert col.inferred_type is InferredType.NUMERIC