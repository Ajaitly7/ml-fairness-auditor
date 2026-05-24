"""
fairness/metrics.py
-------------------
Computes five standard fairness metrics from per-subgroup prediction
counts stored in the database.

Metrics
-------
demographic_parity_diff
    |P(Ŷ=1|A=a) - P(Ŷ=1|A=b)| — equal positive prediction rates.
    Threshold: < 0.10

disparate_impact_ratio
    P(Ŷ=1|A=minority) / P(Ŷ=1|A=majority) — 80% rule.
    Threshold: > 0.80

equalized_odds_diff
    max(|ΔTPR|, |ΔFPR|) — equal error rates across groups.
    Threshold: < 0.10

equal_opportunity_diff
    |TPR_a - TPR_b| — equal true positive rates (recall parity).
    Threshold: < 0.10

calibration_error_diff
    |CE_a - CE_b| where CE = |positive_rate - predicted_pos_rate|.
    Threshold: < 0.05
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection


# ── Thresholds ────────────────────────────────────────────────────────────────

THRESHOLDS: Dict[str, float] = {
    "demographic_parity_diff":  0.10,
    "disparate_impact_ratio":   0.80,   # must be ABOVE this
    "equalized_odds_diff":      0.10,
    "equal_opportunity_diff":   0.10,
    "calibration_error_diff":   0.05,
}


def _passes(metric_name: str, value: float) -> bool:
    threshold = THRESHOLDS[metric_name]
    if metric_name == "disparate_impact_ratio":
        return value >= threshold
    return abs(value) < threshold


# ── Per-attribute metric computation ─────────────────────────────────────────

class FairnessMetricsEngine:
    """
    Reads subgroup_predictions from DB and computes all five fairness
    metrics for every pair of groups within each sensitive attribute.
    Stores results in fairness_metrics table.
    """

    def _get_subgroup_stats(
        self,
        db: DatabaseConnection,
        experiment_id: int,
        attribute: str,
    ) -> List[Dict]:
        """
        Fetch predicted_pos_rate, tpr, fpr, and base positive_rate
        for every subgroup value of the given attribute.
        """
        sql = """
        SELECT
            sg.value,
            sp.predicted_pos_rate,
            sp.tpr,
            sp.fpr,
            sp.n_samples,
            sg.positive_rate  AS base_positive_rate
        FROM subgroup_predictions sp
        JOIN subgroups sg ON sg.id = sp.subgroup_id
        WHERE sp.experiment_id = ?
          AND sg.attribute     = ?
          AND sg.split         = 'test'
        ORDER BY sp.predicted_pos_rate DESC
        """
        rows = db.fetchall(sql, (experiment_id, attribute))
        return [dict(r) for r in rows]

    def compute_for_attribute(
        self,
        db: DatabaseConnection,
        experiment_id: int,
        attribute: str,
    ) -> List[Dict]:
        """
        Compute all fairness metrics comparing the group with the
        highest positive prediction rate (reference) against all others.
        Returns list of metric result dicts.
        """
        groups = self._get_subgroup_stats(db, experiment_id, attribute)
        if len(groups) < 2:
            return []

        # Reference group = highest predicted positive rate
        ref = groups[0]
        results = []

        for comp in groups[1:]:
            ref_val  = ref["value"]
            comp_val = comp["value"]

            # 1. Demographic Parity Difference
            dp_diff = abs(
                (ref["predicted_pos_rate"] or 0.0) -
                (comp["predicted_pos_rate"] or 0.0)
            )

            # 2. Disparate Impact Ratio
            ref_rate  = ref["predicted_pos_rate"] or 1e-9
            comp_rate = comp["predicted_pos_rate"] or 0.0
            di_ratio  = comp_rate / ref_rate if ref_rate > 0 else 0.0

            # 3. Equalized Odds Difference
            tpr_diff = abs((ref["tpr"] or 0.0) - (comp["tpr"] or 0.0))
            fpr_diff = abs((ref["fpr"] or 0.0) - (comp["fpr"] or 0.0))
            eo_diff  = max(tpr_diff, fpr_diff)

            # 4. Equal Opportunity Difference (TPR gap only)
            eop_diff = tpr_diff

            # 5. Calibration Error Difference
            ref_ce  = abs((ref["base_positive_rate"]  or 0.0) -
                          (ref["predicted_pos_rate"]   or 0.0))
            comp_ce = abs((comp["base_positive_rate"] or 0.0) -
                          (comp["predicted_pos_rate"]  or 0.0))
            cal_diff = abs(ref_ce - comp_ce)

            for metric_name, value in [
                ("demographic_parity_diff",  dp_diff),
                ("disparate_impact_ratio",   di_ratio),
                ("equalized_odds_diff",      eo_diff),
                ("equal_opportunity_diff",   eop_diff),
                ("calibration_error_diff",   cal_diff),
            ]:
                passes = _passes(metric_name, value)
                results.append({
                    "experiment_id":    experiment_id,
                    "attribute":        attribute,
                    "metric_name":      metric_name,
                    "value":            round(value, 4),
                    "reference_group":  ref_val,
                    "comparison_group": comp_val,
                    "passes_threshold": int(passes),
                    "threshold_used":   THRESHOLDS[metric_name],
                })

        return results

    def compute_all(
        self,
        db: DatabaseConnection,
        experiment_id: int,
        attributes: List[str],
    ) -> int:
        """
        Compute and store all fairness metrics for the given experiment
        across all specified sensitive attributes.
        Returns total number of metric rows written.
        """
        # Clear existing metrics for this experiment
        db.execute(
            "DELETE FROM fairness_metrics WHERE experiment_id = ?",
            (experiment_id,),
        )

        total = 0
        for attr in attributes:
            metric_rows = self.compute_for_attribute(db, experiment_id, attr)
            for m in metric_rows:
                db.execute(
                    """
                    INSERT INTO fairness_metrics
                        (experiment_id, attribute, metric_name, value,
                         reference_group, comparison_group,
                         passes_threshold, threshold_used)
                    VALUES (?,?,?,?,?,?,?,?)
                    """,
                    (
                        m["experiment_id"], m["attribute"], m["metric_name"],
                        m["value"], m["reference_group"], m["comparison_group"],
                        m["passes_threshold"], m["threshold_used"],
                    ),
                )
                total += 1
        db.commit()
        return total

    def get_failing_metrics(
        self, db: DatabaseConnection, experiment_id: int
    ) -> List[Dict]:
        """Return all metrics that fail their fairness threshold."""
        rows = db.fetchall(
            """
            SELECT attribute, metric_name, value, reference_group,
                   comparison_group, threshold_used
            FROM fairness_metrics
            WHERE experiment_id = ? AND passes_threshold = 0
            ORDER BY attribute, metric_name
            """,
            (experiment_id,),
        )
        return [dict(r) for r in rows]

    def summary_by_model(self, db: DatabaseConnection) -> List[Dict]:
        """
        Return per-model pass/fail counts across all fairness metrics.
        """
        sql = """
        SELECT
            e.model_name,
            COUNT(*)                                          AS total_metrics,
            SUM(fm.passes_threshold)                         AS passed,
            COUNT(*) - SUM(fm.passes_threshold)              AS failed
        FROM fairness_metrics fm
        JOIN experiments e ON e.id = fm.experiment_id
        GROUP BY e.model_name
        ORDER BY passed DESC
        """
        rows = db.fetchall(sql)
        return [dict(r) for r in rows]
