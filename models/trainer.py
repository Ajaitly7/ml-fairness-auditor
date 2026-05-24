"""
models/trainer.py
-----------------
Trains three classifiers on the preprocessed Adult dataset and
persists experiment records to SQLite.

Classifiers
-----------
1. Logistic Regression  — fast, interpretable baseline
2. Random Forest        — ensemble, captures non-linearities
3. XGBoost              — gradient boosting, typically highest accuracy

Each training run creates an Experiment row and returns the fitted
sklearn-compatible estimator alongside its experiment_id.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection


# ── Default hyperparameters ───────────────────────────────────────────────────

DEFAULT_PARAMS: Dict[str, Dict[str, Any]] = {
    "logistic_regression": {
        "max_iter": 1000,
        "C": 1.0,
        "solver": "lbfgs",
        "random_state": 42,
    },
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_leaf": 5,
        "random_state": 42,
        "n_jobs": -1,
    },
    "gradient_boosting": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "random_state": 42,
    },
}


def _build_estimator(model_name: str, params: Dict[str, Any]):
    """Instantiate a sklearn-compatible estimator by name."""
    if model_name == "logistic_regression":
        return LogisticRegression(**params)
    elif model_name == "random_forest":
        return RandomForestClassifier(**params)
    elif model_name == "gradient_boosting":
        return GradientBoostingClassifier(**params)
    raise ValueError(f"Unknown model: {model_name}")


class ModelTrainer:
    """
    Trains all three classifiers and stores experiment metadata in DB.
    """

    def __init__(self, dataset_id: int, random_seed: int = 42):
        self.dataset_id  = dataset_id
        self.random_seed = random_seed

    def train_one(
        self,
        db: DatabaseConnection,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        params: Dict[str, Any] = None,
    ) -> Tuple[Any, int]:
        """
        Train a single model, persist the experiment record, and return
        (fitted_estimator, experiment_id).
        """
        if params is None:
            params = DEFAULT_PARAMS[model_name]

        estimator = _build_estimator(model_name, params)
        print(f"  Training {model_name}...")
        estimator.fit(X_train, y_train)

        # Persist experiment
        db.execute(
            """
            INSERT INTO experiments (dataset_id, model_name, hyperparams, random_seed)
            VALUES (?, ?, ?, ?)
            """,
            (self.dataset_id, model_name, json.dumps(params), self.random_seed),
        )
        db.commit()
        experiment_id = db.last_insert_id()
        print(f"    → experiment_id={experiment_id}")

        return estimator, experiment_id

    def train_all(
        self,
        db: DatabaseConnection,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> Dict[str, Tuple[Any, int]]:
        """
        Train all three classifiers.
        Returns {model_name: (estimator, experiment_id)}.
        """
        results = {}
        for name in DEFAULT_PARAMS:
            estimator, exp_id = self.train_one(db, name, X_train, y_train)
            results[name] = (estimator, exp_id)
        return results
