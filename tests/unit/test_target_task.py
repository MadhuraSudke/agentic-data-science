from agentic_ds.domain.enums import TaskType
from agentic_ds.ingestion.profiler import profile_dataset
from agentic_ds.planning.target_detection import suggest_targets
from agentic_ds.planning.task_detection import infer_task
from tests.fixtures.synthetic import make_binary_dataset, make_one_class_dataset, make_regression_dataset


def test_target_suggestions_are_ranked_explained_and_uncertain():
    df = make_binary_dataset()
    s = suggest_targets(df, profile_dataset(df, "f.csv"))
    assert s[0].column == "churned" and s[0].reasons
    assert all(x.score <= 0.9 for x in s)
    assert "customer_id" not in {x.column for x in s}


def test_task_inference():
    assert infer_task(make_binary_dataset(), "churned").task_type is TaskType.BINARY_CLASSIFICATION
    assert infer_task(make_regression_dataset(), "y").task_type is TaskType.REGRESSION


def test_unsupported_target_explained_not_raised():
    d = infer_task(make_one_class_dataset(), "label")
    assert not d.supported and "single value" in d.reason