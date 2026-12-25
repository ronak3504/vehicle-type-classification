"""Load the trained model and classify vehicles.

Usage: python -m vehicle_type.predict vehicles.csv --output predictions.csv
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from .config import METADATA_FILE, MODEL_DIR, MODEL_FILE
from .features import SPECS, check_features


class ModelNotFoundError(FileNotFoundError):
    """No trained model has been saved yet."""


class ModelLoadError(RuntimeError):
    """The saved model exists but cannot be used."""


class InvalidVehicleError(ValueError):
    """The input is not something the model can classify."""


@dataclass(frozen=True)
class Prediction:
    vehicle_class: int
    probabilities: dict[int, float]
    warnings: list[str]


class VehicleClassifier:
    def __init__(self, model, metadata: dict):
        self.model = model
        self.metadata = metadata
        self.inputs = metadata["inputs"]

    @classmethod
    def load(cls, model_dir: Path = MODEL_DIR) -> "VehicleClassifier":
        """Load saved artifacts. joblib files can run code, so only load ones you trust."""
        model_path, meta_path = Path(model_dir) / MODEL_FILE, Path(model_dir) / METADATA_FILE
        absent = [p.name for p in (model_path, meta_path) if not p.is_file()]
        if absent:
            raise ModelNotFoundError(
                f"Missing {', '.join(absent)} in {model_dir}. "
                "Add the dataset (see data/README.md), then run: python -m vehicle_type.train"
            )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            trained_with = metadata["sklearn_version"]
            if trained_with != sklearn.__version__:
                raise ModelLoadError(
                    f"The model was trained with scikit-learn {trained_with}, but "
                    f"{sklearn.__version__} is installed. Retrain the model."
                )
            return cls(joblib.load(model_path), metadata)
        except ModelLoadError:
            raise
        except Exception as exc:  # a damaged pickle can raise almost anything
            raise ModelLoadError(f"Could not load the saved model: {exc}. Retrain it.") from exc

    def predict_many(self, vehicles: pd.DataFrame) -> list[Prediction]:
        """Classify each row. Impossible values raise; unusual ones only add a warning."""
        try:
            X = check_features(vehicles)
        except ValueError as exc:
            raise InvalidVehicleError(str(exc)) from exc
        classes = [int(c) for c in self.model.classes_]
        predictions = []
        for (_, row), probs in zip(X.iterrows(), self.model.predict_proba(X)):
            by_class = dict(zip(classes, map(float, probs)))
            predictions.append(
                Prediction(max(by_class, key=by_class.get), by_class, self._range_warnings(row))
            )
        return predictions

    def predict(self, vehicle: dict) -> Prediction:
        return self.predict_many(pd.DataFrame([vehicle]))[0]

    def _range_warnings(self, row: pd.Series) -> list[str]:
        warnings = []
        for spec in SPECS:
            low, high = self.inputs["ranges"][spec.name]
            if not low <= row[spec.name] <= high:
                warnings.append(
                    f"{spec.label} is outside the training range ({low:g} to {high:g})."
                )
        return warnings


def main() -> int:
    p = argparse.ArgumentParser(description="Classify the vehicles in a CSV file.")
    p.add_argument("input", type=Path, help="CSV with the 20 feature columns")
    p.add_argument("--output", type=Path, help="write a CSV here instead of printing it")
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = p.parse_args()
    try:
        classifier = VehicleClassifier.load(args.model_dir)
        vehicles = pd.read_csv(args.input)
        predictions = classifier.predict_many(vehicles)
        result = pd.DataFrame(
            {
                "predicted_class": r.vehicle_class,
                **{f"probability_{c}": round(v, 4) for c, v in r.probabilities.items()},
                "warnings": " ".join(r.warnings),
            }
            for r in predictions
        )
        if "vehicle_id" in vehicles:
            result.insert(0, "vehicle_id", vehicles["vehicle_id"].to_numpy())
        if args.output:
            result.to_csv(args.output, index=False)
            print(f"Wrote {len(result)} predictions to {args.output}")
        else:
            print(result.to_csv(index=False), end="")
    except (ModelLoadError, InvalidVehicleError, OSError, UnicodeDecodeError,
            pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
