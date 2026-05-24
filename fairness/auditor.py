"""
fairness/auditor.py
-------------------
Orchestrates the full fairness audit for all experiments in the DB.
Runs the metrics engine across all sensitive attributes and all models,
then surfaces a cross-model comparison summary.
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection
from fairness.metrics import FairnessMetricsEngine
from data.loader import SENSITIVE_ATTRIBUTES


class FairnessAuditor:
    """
    Runs fairness metrics for every experiment × sensitive attribute
    and provides cross-model comparison queries.
    """

    def __init__(self, attributes: List[str] = None):
        self.attributes = attributes or SENSITIVE_ATTRIBUTES
        self.engine     = FairnessMetricsEngine()

    def audit_all(self, db: DatabaseConnection) -> Dict[str, int]:
        """
        Run fairness audit for every experiment in the DB.
        Returns {model_name: metrics_written}.
        """
        experiments = db.fetchall(
            "SELECT id, model_name FROM experiments ORDER BY id"
        )
        results = {}
        for exp in experiments:
            count = self.engine.compute_all(
                db, exp["id"], self.attributes
            )
            results[exp["model_name"]] = count
            print(f"  [{exp['model_name']}] {count} fairness metrics computed")
        return results

    def cross_model_comparison(self, db: DatabaseConnection) -> pd.DataFrame:
        """
        Return a wide DataFrame comparing pass/fail per metric per model.
        Rows = metrics, Columns = models.
        """
        sql = """
        SELECT
            e.model_name,
            fm.metric_name,
            fm.attribute,
            AVG(fm.value)              AS mean_value,
            SUM(fm.passes_threshold)   AS passes,
            COUNT(*)                   AS total
        FROM fairness_metrics fm
        JOIN experiments e ON e.id = fm.experiment_id
        GROUP BY e.model_name, fm.metric_name, fm.attribute
        ORDER BY fm.attribute, fm.metric_name, e.model_name
        """
        rows = db.fetchall(sql)
        return pd.DataFrame([dict(r) for r in rows])

    def worst_bias_by_attribute(self, db: DatabaseConnection) -> pd.DataFrame:
        """
        For each attribute, find the metric with the largest mean gap
        across all models and group comparisons.
        """
        sql = """
        SELECT
            fm.attribute,
            fm.metric_name,
            fm.comparison_group,
            e.model_name,
            fm.value,
            fm.passes_threshold
        FROM fairness_metrics fm
        JOIN experiments e ON e.id = fm.experiment_id
        WHERE fm.passes_threshold = 0
        ORDER BY fm.attribute, ABS(fm.value) DESC
        """
        rows = db.fetchall(sql)
        return pd.DataFrame([dict(r) for r in rows])

    def fairness_scorecard(self, db: DatabaseConnection) -> pd.DataFrame:
        """
        Return a per-model fairness scorecard: pass rate across all
        metrics and attributes.
        """
        rows = self.engine.summary_by_model(db)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["pass_rate"] = (df["passed"] / df["total_metrics"] * 100).round(1)
        return df.sort_values("pass_rate", ascending=False)
