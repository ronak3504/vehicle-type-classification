"""Candidate models and their hyperparameter searches."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import SEED

SCORING = {"accuracy": "accuracy", "macro_f1": "f1_macro", "roc_auc": "roc_auc_ovr"}


def build_searches(cv, quick: bool = False, n_jobs: int = 1) -> dict:
    """Return an unfitted search per candidate. `quick` shrinks them for smoke runs.

    Preprocessing lives inside each pipeline, so it is refitted on every training fold.
    """
    options = {"cv": cv, "scoring": SCORING, "refit": "accuracy", "n_jobs": n_jobs}

    def grid(model, params):
        if quick:
            params = {name: values[:1] for name, values in params.items()}
        return GridSearchCV(model, params, **options)

    forest_space = {
        "n_estimators": [20] if quick else [200, 400, 600],
        "max_depth": [None, 8, 12, 16, 24],
        "min_samples_leaf": [1, 2, 3, 5, 8],
        "max_features": ["sqrt", "log2", 0.3, 0.5],
        "criterion": ["gini", "entropy"],
    }
    return {
        "baseline": grid(DummyClassifier(), {"strategy": ["prior"]}),
        "logistic_regression": grid(
            Pipeline([
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
            ]),
            # L2 penalty strength; higher is stronger.
            {"clf__alpha": [3.0, 0.01, 0.1, 0.3, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0]},
        ),
        "decision_tree": grid(
            DecisionTreeClassifier(random_state=SEED),
            {
                "criterion": ["entropy", "gini"],
                "max_depth": [7, 3, 4, 5, 6, 8, 10, 12, None],
                "min_samples_leaf": [5, 1, 2, 10, 20, 40],
                "ccp_alpha": [0.001, 0, 0.0005, 0.002, 0.005],
            },
        ),
        "naive_bayes": grid(
            Pipeline([("prep", "passthrough"), ("clf", GaussianNB())]),
            {
                "prep": [
                    make_pipeline(StandardScaler(), PCA(whiten=True, random_state=SEED)),
                    PowerTransformer(),
                    "passthrough",
                ],
                "clf__var_smoothing": np.logspace(1, -11, 13).tolist(),
            },
        ),
        "random_forest": RandomizedSearchCV(
            RandomForestClassifier(random_state=SEED),
            forest_space,
            n_iter=1 if quick else 20,
            random_state=SEED,
            **options,
        ),
    }
