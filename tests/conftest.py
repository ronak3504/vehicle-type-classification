"""Synthetic data with the same schema as the real dataset, so tests need no download."""

import numpy as np
import pandas as pd
import pytest

from vehicle_type.features import FEATURES, SPECS
from vehicle_type.train import train


def make_vehicles(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Three overlapping classes, plus exact copies of some rows under new ids."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    df = pd.DataFrame(
        {
            s.name: (100 + 10 * ((y + i) % 3) + rng.normal(0, 6, n)).round(s.decimals)
            for i, s in enumerate(SPECS)
        }
    )
    df["vehicle_class"] = y
    df = pd.concat([df, df.head(n // 3)], ignore_index=True)
    df.insert(0, "vehicle_id", np.arange(len(df)))
    return df


@pytest.fixture
def vehicles():
    return make_vehicles()


@pytest.fixture
def vehicle(vehicles):
    return vehicles.loc[0, FEATURES].to_dict()


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Run the real training code once, with tiny searches."""
    root = tmp_path_factory.mktemp("run")
    make_vehicles().to_csv(root / "train.csv", index=False)
    metadata = train(root / "train.csv", root / "models", root / "reports", folds=2, quick=True)
    return root, metadata
