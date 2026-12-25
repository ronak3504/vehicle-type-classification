import json

import pandas as pd
import pytest

from vehicle_type.data import DataError
from vehicle_type.models import build_searches
from vehicle_type.train import train


def test_training_writes_consistent_outputs(trained):
    root, metadata = trained
    metrics = json.loads((root / "reports" / "metrics.json").read_text())
    comparison = pd.read_csv(root / "reports" / "model_comparison.csv")
    assert metrics == metadata["metrics"]
    assert (root / "models" / "model.joblib").is_file()
    assert set(comparison["model"]) == set(build_searches(cv=2))
    assert metrics["model"] == comparison["model"][0] != "baseline"


def test_scores_use_only_distinct_holdout_rows(trained):
    metrics = trained[1]["metrics"]
    assert metrics["rows"] == 300 and metrics["holdout_rows"] == 60
    matrix = metrics["holdout"]["confusion_matrix"]
    assert sum(map(sum, matrix)) == 60
    assert metrics["holdout"]["accuracy"] == pytest.approx(sum(matrix[i][i] for i in range(3)) / 60)


def test_holdout_is_never_seen_during_tuning(vehicles, tmp_path, monkeypatch):
    """Tuning must see 240 of the 300 distinct vehicles, and scoring the other 60."""
    import vehicle_type.train as module

    seen = {}
    real_build, real_evaluate = module.build_searches, module.evaluate

    def spy_build(*args):
        search = real_build(*args)["logistic_regression"]
        real_fit = search.fit
        search.fit = lambda X, y: seen.update(tuned=set(X.index)) or real_fit(X, y)
        return {"logistic_regression": search}

    def spy_evaluate(model, X, y):
        seen["scored"] = set(X.index)
        return real_evaluate(model, X, y)

    monkeypatch.setattr(module, "build_searches", spy_build)
    monkeypatch.setattr(module, "evaluate", spy_evaluate)
    vehicles.to_csv(tmp_path / "train.csv", index=False)
    module.train(tmp_path / "train.csv", tmp_path, tmp_path, folds=2, quick=True)
    assert len(seen["tuned"]) == 240 and len(seen["scored"]) == 60
    assert not seen["tuned"] & seen["scored"]


def test_training_is_reproducible(trained, tmp_path):
    root, metadata = trained
    again = train(root / "train.csv", tmp_path, tmp_path, folds=2, quick=True)
    assert again["metrics"] == metadata["metrics"]


def test_too_little_data_is_rejected(vehicles, tmp_path):
    vehicles.head(9).to_csv(tmp_path / "train.csv", index=False)
    with pytest.raises(DataError, match="at least"):
        train(tmp_path / "train.csv", tmp_path, tmp_path)
