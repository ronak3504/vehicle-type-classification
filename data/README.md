# Data

Place the training file here as `vehicle_train_10000.csv`. It is not included in this repository,
and everything else in this folder is ignored by git.

It has 10,000 rows, of which 7,500 are distinct vehicles. All columns are required and numeric.

| Columns | Meaning |
|---|---|
| `engine_displacement_l`, `horsepower_hp`, `torque_nm`, `engine_cylinders`, `battery_capacity_kwh` | Engine and battery |
| `vehicle_length_mm`, `vehicle_width_mm`, `vehicle_height_mm`, `wheelbase_mm`, `vehicle_weight_kg`, `ground_clearance_mm`, `cargo_capacity_l` | Size and weight |
| `acceleration_0_100_kmh_s`, `braking_distance_m`, `turning_radius_m`, `tire_width_mm`, `drag_coefficient` | Performance |
| `city_fuel_efficiency_kmpl`, `highway_fuel_efficiency_kmpl`, `fuel_tank_capacity_l` | Fuel |
| `vehicle_class` | Target: `0`, `1` or `2` (the source does not name the classes) |

Extra columns such as `vehicle_id` are ignored.
