import pytest

from agentic_ds.domain.enums import TaskType
from agentic_ds.domain.exceptions import ModelingError
from agentic_ds.domain.schemas import AnalysisConfig
from agentic_ds.modeling.preprocessing import build_preprocessor, prepare_data, split_data
from tests.fixtures.synthetic import make_binary_dataset, make_one_class_dataset

CFG = AnalysisConfig(target_column="churned", target_confirmed=True,
                     task_type=TaskType.BINARY_CLASSIFICATION, excluded_columns=["customer_id"])


def test_target_not_in_features_and_source_unmodified():
    df = make_binary_dataset()
    before = df.copy()
    prepared = prepare_data(df, CFG)
    assert "churned" not in prepared.X.columns and "customer_id" not in prepared.X.columns
    assert df.equals(before)


def test_imputer_fitted_on_training_data_only():
    prepared = prepare_data(make_binary_dataset(), CFG)
    split = split_data(prepared.X, prepared.y, CFG)
    pre = build_preprocessor(prepared.numeric, prepared.categorical).fit(split.X_train)
    stats = pre.named_transformers_["numeric"].named_steps["imputer"].statistics_
    expected = split.X_train[prepared.numeric].median().to_numpy()
    assert stats == pytest.approx(expected, nan_ok=True)


def test_one_class_target_gives_clear_error():
    cfg = CFG.model_copy(update={"target_column": "label", "excluded_columns": []})
    with pytest.raises(ModelingError):
        prepare_data(make_one_class_dataset(), cfg)