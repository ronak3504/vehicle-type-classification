"""Paths and constants shared by training, inference and the app."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "vehicle_train_10000.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"

SEED = 42
TARGET = "vehicle_class"
CLASSES = [0, 1, 2]

# The dataset does not name its classes. These notes summarise the average feature values
# of each class; they are an interpretation, not ground-truth names.
CLASS_PROFILES = {
    0: "smallest engines and best fuel efficiency (compact-like)",
    1: "largest and heaviest, with the longest braking distance (SUV-like)",
    2: "most powerful, lightest and quickest to 100 km/h (sporty)",
}
