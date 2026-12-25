"""Load and validate the training data."""

from pathlib import Path

import pandas as pd

from .config import CLASSES, TARGET
from .features import FEATURES, check_features


class DataError(ValueError):
    """The training data is missing or does not match the expected schema."""


def load_training_data(path: Path) -> pd.DataFrame:
    """Read the CSV, validate it and drop duplicate vehicles."""
    path = Path(path)
    if not path.is_file():
        raise DataError(
            f"Training data not found at {path}. "
            "Add the CSV there (see data/README.md) or pass --data."
        )
    try:
        df = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataError(f"Could not read {path} as a CSV file: {exc}") from exc
    return clean_training_data(df)


def clean_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the features and target, with one row per distinct vehicle.

    A quarter of the source rows are exact copies under a different id. They must go before
    any split, or a copy could land in both the training and evaluation sets.
    """
    if TARGET not in df.columns:
        raise DataError(f"Missing required column: {TARGET}")
    try:
        clean = check_features(df)
    except ValueError as exc:
        raise DataError(str(exc)) from exc
    if not df[TARGET].isin(CLASSES).all():
        raise DataError(f"{TARGET} must only contain {CLASSES}.")
    clean[TARGET] = df[TARGET].astype(int)

    clean = clean.drop_duplicates()
    conflicts = int(clean.duplicated(FEATURES).sum())
    if conflicts:
        raise DataError(f"{conflicts} vehicles appear with more than one class.")
    return clean.reset_index(drop=True)
