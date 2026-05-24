"""
models/evaluator.py
-------------------
Computes and stores overall model performance metrics and
per-subgroup prediction counts for every trained experiment.

Overall metrics stored: accuracy, precision, recall, F1, ROC-AUC
Per-subgroup metrics stored: confusion matrix counts, TPR, FPR,
  predicted positive rate — used by the fairness metrics engine.
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection


class ModelEvaluator:
    """
    Evaluates a fitted estimator on train and test splits,
    stores overall metrics and per-subgroup predictions in DB.
    """

    def evaluate(
        self,
        db: DatabaseConnection,
        experiment_id: int,
        estimator: Any,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute and store overall metrics for both splits.
        Returns test-split metric dict.
        """
        results = {}
        for split, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
            y_pred   = estimator.predict(X)
            y_prob   = estimator.predict_proba(X)[:, 1]

            metrics = {
                "accuracy":        round(accuracy_score(y, y_pred), 4),
                "precision_score": round(precision_score(y, y_pred, zero_division=0), 4),
                "recall":          round(recall_score(y, y_pred, zero_division=0), 4),
                "f1":              round(f1_score(y, y_pred, zero_division=0), 4),
                "roc_auc":         round(roc_auc_score(y, y_prob), 4),
            }

            db.execute(
                """
                INSERT INTO model_metrics
                    (experiment_id, split, accuracy, precision_score,
                     recall, f1, roc_auc)
                VALUES (?,?,?,?,?,?,?)
                """,
                (
                    experiment_id, split,
                    metrics["accuracy"], metrics["precision_score"],
                    metrics["recall"],   metrics["f1"], metrics["roc_auc"],
                ),
            )
            if split == "test":
                results = metrics

        db.commit()
        return results

    def evaluate_subgroups(
        self,
        db: DatabaseConnection,
        experiment_id: int,
        dataset_id: int,
        estimator: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        meta_test: pd.DataFrame,
    ) -> None:
        """
        For each sensitive attribute × value, compute confusion matrix
        counts + TPR/FPR and store in subgroup_predictions table.
        """
        y_pred = estimator.predict(X_test)

        # Fetch subgroup IDs for test split
        subgroup_rows = db.fetchall(
            "SELECT id, attribute, value FROM subgroups "
            "WHERE dataset_id = ? AND split = 'test'",
            (dataset_id,),
        )

        for row in subgroup_rows:
            attr  = row["attribute"]
            val   = row["value"]
            sg_id = row["id"]

            if attr not in meta_test.columns:
                continue

            mask = meta_test[attr].astype(str) == str(val)
            if mask.sum() == 0:
                continue

            y_true_sg = y_test[mask]
            y_pred_sg = y_pred[mask]

            tp = int(((y_true_sg == 1) & (y_pred_sg == 1)).sum())
            fp = int(((y_true_sg == 0) & (y_pred_sg == 1)).sum())
            tn = int(((y_true_sg == 0) & (y_pred_sg == 0)).sum())
            fn = int(((y_true_sg == 1) & (y_pred_sg == 0)).sum())
            n  = int(mask.sum())

            pos_pred_rate = (tp + fp) / n if n > 0 else 0.0
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

            db.execute(
                """
                INSERT OR IGNORE INTO subgroup_predictions
                    (experiment_id, subgroup_id, n_samples,
                     n_positive_pred, n_true_positive, n_false_positive,
                     n_true_negative, n_false_negative,
                     predicted_pos_rate, tpr, fpr)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    experiment_id, sg_id, n,
                    tp + fp, tp, fp, tn, fn,
                    round(pos_pred_rate, 4),
                    round(tpr, 4),
                    round(fpr, 4),
                ),
            )
        db.commit()

    def get_metrics_table(self, db: DatabaseConnection) -> pd.DataFrame:
        """Return a tidy DataFrame of all test-split metrics per model."""
        rows = db.fetchall(
            """
            SELECT e.model_name, mm.accuracy, mm.precision_score,
                   mm.recall, mm.f1, mm.roc_auc
            FROM model_metrics mm
            JOIN experiments e ON e.id = mm.experiment_id
            WHERE mm.split = 'test'
            ORDER BY mm.roc_auc DESC
            """
        )
        return pd.DataFrame([dict(r) for r in rows])
