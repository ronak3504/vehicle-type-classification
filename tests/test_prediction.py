import json
import shutil
import sys

import pandas as pd
import pytest

from vehicle_type import predict as module
from vehicle_type.predict import (
    InvalidVehicleError,
    ModelLoadError,
    ModelNotFoundError,
    VehicleClassifier,
)


@pytest.fixture
def classifier(trained):
    return VehicleClassifier.load(trained[0] / "models")


def test_prediction_is_a_valid_distribution(classifier, vehicle):
    result = classifier.predict(vehicle)
    assert set(result.probabilities) == {0, 1, 2}
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert result.vehicle_class == max(result.probabilities, key=result.probabilities.get)
    assert result.warnings == []


def test_learns_the_synthetic_classes(classifier, vehicles):
    predicted = [r.vehicle_class for r in classifier.predict_many(vehicles)]
    assert (vehicles["vehicle_class"] == predicted).mean() > 0.9


def test_column_order_does_not_matter(classifier, vehicle):
    assert classifier.predict(dict(reversed(vehicle.items()))) == classifier.predict(vehicle)


def test_unusual_values_warn(classifier, vehicle):
    result = classifier.predict(vehicle | {"horsepower_hp": 5000})
    assert len(result.warnings) == 1 and "Horsepower" in result.warnings[0]


@pytest.mark.parametrize(
    "change", [{"horsepower_hp": -1}, {"horsepower_hp": None}, {"engine_cylinders": 4.5}]
)
def test_impossible_values_are_rejected(classifier, vehicle, change):
    with pytest.raises(InvalidVehicleError, match=next(iter(change))):
        classifier.predict(vehicle | change)


def test_missing_feature_is_rejected(classifier, vehicle):
    del vehicle["torque_nm"]
    with pytest.raises(InvalidVehicleError, match="torque_nm"):
        classifier.predict(vehicle)


def test_missing_model_is_reported(tmp_path):
    with pytest.raises(ModelNotFoundError, match="vehicle_type.train"):
        VehicleClassifier.load(tmp_path)


def test_damaged_or_outdated_model_is_reported(trained, tmp_path):
    copy = tmp_path / "models"
    shutil.copytree(trained[0] / "models", copy)
    (copy / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelLoadError, match="Could not load"):
        VehicleClassifier.load(copy)
    meta = json.loads((copy / "metadata.json").read_text())
    (copy / "metadata.json").write_text(json.dumps(meta | {"sklearn_version": "0.1"}))
    with pytest.raises(ModelLoadError, match="0.1"):
        VehicleClassifier.load(copy)


def test_command_line(trained, vehicles, tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "in.csv", tmp_path / "out.csv"
    vehicles.head(5).to_csv(source, index=False)
    argv = ["predict", str(source), "--model-dir", str(trained[0] / "models")]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(output)])
    assert module.main() == 0
    result = pd.read_csv(output)
    assert result["vehicle_id"].tolist() == [0, 1, 2, 3, 4]
    assert result["predicted_class"].isin([0, 1, 2]).all()

    monkeypatch.setattr(sys, "argv", ["predict", str(tmp_path / "none.csv"), *argv[2:]])
    assert module.main() == 1
    assert "Error" in capsys.readouterr().err
