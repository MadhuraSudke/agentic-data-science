import math

import pytest
from sklearn.base import BaseEstimator

from agentic_ds.domain.enums import ModelStatus, TaskType
from agentic_ds.domain.schemas import AnalysisConfig
from agentic_ds.modeling import trainer
from agentic_ds.modeling.evaluation import select_best
from tests.fixtures.synthetic import make_binary_dataset, make_regression_dataset


class _Boom(BaseEstimator):
    def fit(self, X, y):
        raise RuntimeError("boom")


def _cfg(**kw):
    base = dict(target_column="churned", target_confirmed=True,
                task_type=TaskType.BINARY_CLASSIFICATION, excluded_columns=["customer_id"],
                selected_models=["logistic_regression", "random_forest"])
    return AnalysisConfig(**{**base, **kw})


def _finite_or_none(metrics):
    for v in metrics.values():
        if isinstance(v, float):
            assert math.isfinite(v)


def test_classification_metrics_finite():
    out = trainer.train_models(make_binary_dataset(), _cfg(cv_folds=3))
    assert all(r.status is ModelStatus.SUCCEEDED for r in out.results)
    for r in out.results:
        _finite_or_none(r.metrics)
        assert "confusion_matrix" in r.metrics
    assert select_best(out.results, out.primary_metric) is not None


def test_one_model_failure_does_not_block_others(monkeypatch):
    monkeypatch.setitem(trainer.MODEL_FACTORIES, "random_forest", lambda t, s: _Boom())
    out = trainer.train_models(make_binary_dataset(), _cfg())
    status = {r.model_name: r.status for r in out.results}
    assert status["random_forest"] is ModelStatus.FAILED
    assert status["logistic_regression"] is ModelStatus.SUCCEEDED


def test_regression_metrics():
    cfg = AnalysisConfig(target_column="y", target_confirmed=True, task_type=TaskType.REGRESSION,
                         selected_models=["ridge"])
    out = trainer.train_models(make_regression_dataset(), cfg)
    assert out.results[0].metrics["r2"] == pytest.approx(1.0, abs=0.05)


def test_unsupported_model_for_task_is_skipped():
    out = trainer.train_models(make_binary_dataset(), _cfg(selected_models=["ridge", "nope"]))
    assert [r.status for r in out.results] == [ModelStatus.SKIPPED, ModelStatus.SKIPPED]