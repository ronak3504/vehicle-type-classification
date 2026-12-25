import numpy as np
import pytest

from vehicle_type.config import TARGET
from vehicle_type.data import DataError, clean_training_data, load_training_data
from vehicle_type.features import FEATURES


def test_duplicates_and_id_are_removed(vehicles):
    clean = clean_training_data(vehicles)
    assert len(vehicles) == 400 and len(clean) == 300
    assert list(clean.columns) == [*FEATURES, TARGET]
    assert not clean.duplicated(FEATURES).any()


def test_conflicting_labels_are_rejected(vehicles):
    vehicles.loc[300, TARGET] = 1  # row 300 is a copy of row 0, which is class 0
    with pytest.raises(DataError, match="more than one class"):
        clean_training_data(vehicles)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0, -5, "heavy"])
def test_bad_feature_values_are_rejected(vehicles, bad):
    vehicles["vehicle_weight_kg"] = vehicles["vehicle_weight_kg"].astype(object)
    vehicles.loc[0, "vehicle_weight_kg"] = bad
    with pytest.raises(DataError, match="vehicle_weight_kg"):
        clean_training_data(vehicles)


@pytest.mark.parametrize("column", ["torque_nm", TARGET])
def test_missing_column_is_rejected(vehicles, column):
    with pytest.raises(DataError, match=column):
        clean_training_data(vehicles.drop(columns=column))


def test_unknown_class_is_rejected(vehicles):
    vehicles.loc[0, TARGET] = 7
    with pytest.raises(DataError, match=TARGET):
        clean_training_data(vehicles)


def test_missing_and_empty_files_are_reported(tmp_path):
    with pytest.raises(DataError, match="not found"):
        load_training_data(tmp_path / "none.csv")
    (tmp_path / "empty.csv").touch()
    with pytest.raises(DataError, match="Could not read"):
        load_training_data(tmp_path / "empty.csv")
