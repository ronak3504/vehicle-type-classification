"""Tune and compare models, evaluate the winner on a holdout set and save it.

Usage: python -m vehicle_type.train
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import (
    CLASSES, DATA_PATH, METADATA_FILE, MODEL_DIR, MODEL_FILE, REPORTS_DIR, SEED, TARGET,
)
from .data import DataError, load_training_data
from .features import FEATURES
from .models import SCORING, build_searches

HOLDOUT_FRACTION = 0.2


def evaluate(model, X, y) -> dict:
    pred, proba = model.predict(X), model.predict_proba(X)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=CLASSES, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "roc_auc_ovr": float(roc_auc_score(y, proba, multi_class="ovr", labels=CLASSES)),
        "per_class": {
            str(c): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "rows": int(support[i]),
            }
            for i, c in enumerate(CLASSES)
        },
        # Rows are true classes, columns are predicted classes.
        "confusion_matrix": confusion_matrix(y, pred, labels=CLASSES).tolist(),
    }


def summarise_inputs(df: pd.DataFrame) -> dict:
    """Training ranges for input warnings, and typical vehicles for the app's defaults."""
    X = df[FEATURES]
    return {
        "ranges": {c: [float(X[c].min()), float(X[c].max())] for c in FEATURES},
        "typical": X.median().to_dict(),
        "typical_by_class": {
            str(c): df.loc[df[TARGET] == c, FEATURES].median().to_dict() for c in CLASSES
        },
    }


def train(
    data_path: Path = DATA_PATH,
    model_dir: Path = MODEL_DIR,
    reports_dir: Path = REPORTS_DIR,
    folds: int = 5,
    quick: bool = False,
    n_jobs: int = 1,
) -> dict:
    df = load_training_data(data_path)
    X, y = df[FEATURES], df[TARGET]
    smallest = int(y.value_counts().reindex(CLASSES, fill_value=0).min())
    if smallest < 2 * folds:
        raise DataError(f"Each class needs at least {2 * folds} distinct vehicles; found {smallest}.")
    print(f"{len(df)} distinct vehicles")

    # The holdout is set aside before any tuning and used once, for the selected model.
    X_dev, X_hold, y_dev, y_hold = train_test_split(
        X, y, test_size=HOLDOUT_FRACTION, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    searches, rows = build_searches(cv, quick, n_jobs), []
    for name, search in searches.items():
        search.fit(X_dev, y_dev)
        best, results = search.best_index_, search.cv_results_
        row = {"model": name}
        for metric in SCORING:
            row[f"cv_{metric}_mean"] = float(results[f"mean_test_{metric}"][best])
            row[f"cv_{metric}_std"] = float(results[f"std_test_{metric}"][best])
        row["best_params"] = " ".join(str(search.best_params_).split())
        rows.append(row)
        print(f"{name:<20} CV accuracy {row['cv_accuracy_mean']:.4f} "
              f"+/- {row['cv_accuracy_std']:.4f}", flush=True)
    comparison = pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)
    winner = comparison.iloc[0]
    chosen = searches[winner["model"]].best_estimator_

    metrics = {
        "model": winner["model"],
        "best_params": winner["best_params"],
        "rows": len(df),
        "holdout_rows": len(X_hold),
        "cv_folds": folds,
        "quick": quick,
        "cv": {m: float(winner[f"cv_{m}_mean"]) for m in SCORING},
        "holdout": evaluate(chosen, X_hold, y_hold),
    }
    print(f"\nSelected {metrics['model']} {metrics['best_params']}. Holdout: " + ", ".join(
        f"{m} {metrics['holdout'][m]:.4f}" for m in ("accuracy", "macro_f1", "roc_auc_ovr")))

    # The deployed model learns from every row; its quality is estimated by the holdout above.
    final = clone(chosen).fit(X, y)
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "data_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "metrics": metrics,
        "inputs": summarise_inputs(df),
    }

    model_dir, reports_dir = Path(model_dir), Path(reports_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, model_dir / MODEL_FILE, compress=3)
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    print(f"Saved {model_dir / MODEL_FILE} and reports in {reports_dir}")
    return metadata


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="tiny searches, for a smoke run")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 1) // 2),
                   help="parallel workers (default: half the CPU cores)")
    a = p.parse_args()
    if a.folds < 2:
        p.error("--folds must be at least 2")
    try:
        train(a.data, a.model_dir, a.reports_dir, a.folds, a.quick, a.jobs)
    except DataError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
