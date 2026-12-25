"""The 20 input features: how to display them and how to check their values."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    group: str
    decimals: int = 0


SPECS = [
    Feature("engine_displacement_l", "Engine displacement (L)", "Engine and battery", 2),
    Feature("horsepower_hp", "Horsepower (hp)", "Engine and battery"),
    Feature("torque_nm", "Torque (Nm)", "Engine and battery"),
    Feature("engine_cylinders", "Cylinders", "Engine and battery"),
    Feature("battery_capacity_kwh", "Battery capacity (kWh)", "Engine and battery"),
    Feature("vehicle_length_mm", "Length (mm)", "Size and weight"),
    Feature("vehicle_width_mm", "Width (mm)", "Size and weight"),
    Feature("vehicle_height_mm", "Height (mm)", "Size and weight"),
    Feature("wheelbase_mm", "Wheelbase (mm)", "Size and weight"),
    Feature("vehicle_weight_kg", "Weight (kg)", "Size and weight"),
    Feature("ground_clearance_mm", "Ground clearance (mm)", "Size and weight"),
    Feature("cargo_capacity_l", "Cargo capacity (L)", "Size and weight"),
    Feature("acceleration_0_100_kmh_s", "0-100 km/h time (s)", "Performance and efficiency", 2),
    Feature("braking_distance_m", "Braking distance (m)", "Performance and efficiency"),
    Feature("turning_radius_m", "Turning radius (m)", "Performance and efficiency", 2),
    Feature("tire_width_mm", "Tyre width (mm)", "Performance and efficiency"),
    Feature("drag_coefficient", "Drag coefficient", "Performance and efficiency", 2),
    Feature("city_fuel_efficiency_kmpl", "City fuel efficiency (km/L)", "Performance and efficiency", 2),
    Feature("highway_fuel_efficiency_kmpl", "Highway fuel efficiency (km/L)", "Performance and efficiency", 2),
    Feature("fuel_tank_capacity_l", "Fuel tank capacity (L)", "Performance and efficiency"),
]
FEATURES = [f.name for f in SPECS]


def check_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature columns as floats in model order, or raise ValueError.

    Training and inference both use this, so they accept exactly the same input.
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("There are no rows.")
    X = df[FEATURES].copy()
    for col in FEATURES:
        try:
            X[col] = pd.to_numeric(X[col]).astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"'{col}' contains a non-numeric value.") from exc
        if not np.isfinite(X[col]).all():
            raise ValueError(f"'{col}' contains a missing or infinite value.")
        if (X[col] <= 0).any():
            raise ValueError(f"'{col}' must be greater than zero.")
    if (X["engine_cylinders"] % 1 != 0).any():
        raise ValueError("'engine_cylinders' must be a whole number.")
    return X
