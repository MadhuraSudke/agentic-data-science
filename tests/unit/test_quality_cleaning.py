from pandas.testing import assert_frame_equal

from agentic_ds.ingestion.profiler import profile_dataset
from agentic_ds.quality.checks import run_quality_checks
from agentic_ds.quality.cleaning import apply_cleaning_plan, propose_cleaning_plan
from tests.fixtures.synthetic import make_binary_dataset


def _setup():
    df = make_binary_dataset()
    profile = profile_dataset(df, "f.csv")
    report = run_quality_checks(df, profile, target="churned")
    return df, profile, report


def test_findings_counts_are_accurate():
    df, _, report = _setup()
    dup = next(f for f in report.findings if f.code == "duplicate_rows")
    assert dup.details["count"] == int(df.duplicated().sum()) == 3
    assert any(f.code == "constant_column" for f in report.findings)


def test_plan_requires_approval_and_preserves_source():
    df, profile, report = _setup()
    plan = propose_cleaning_plan(df, profile, report)
    assert plan.steps and not any(s.approved_by_user for s in plan.steps)
    snapshot = df.copy()
    unchanged, log = apply_cleaning_plan(df, plan)
    assert log == [] and_frame_equal_ok(unchanged, df)
    approved = plan.model_copy(update={"steps": [
        s.model_copy(update={"approved_by_user": s.operation == "drop_duplicates"})
        for s in plan.steps]})
    cleaned, log = apply_cleaning_plan(df, approved)
    assert len(cleaned) == len(df) - 3 and len(log) == 1
    assert_frame_equal(df, snapshot)


def and_frame_equal_ok(a, b) -> bool:
    assert_frame_equal(a, b)
    return True