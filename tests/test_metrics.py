"""
tests/test_metrics.py
---------------------
Tests for FairnessMetricsEngine — metric computation, DB persistence,
threshold logic, and edge cases.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection
from fairness.metrics import FairnessMetricsEngine, THRESHOLDS, _passes


# ── _passes() unit tests ──────────────────────────────────────────────────────

def test_passes_demographic_parity_below_threshold():
    assert _passes("demographic_parity_diff", 0.05) is True


def test_fails_demographic_parity_above_threshold():
    assert _passes("demographic_parity_diff", 0.15) is False


def test_passes_disparate_impact_above_threshold():
    assert _passes("disparate_impact_ratio", 0.85) is True


def test_fails_disparate_impact_below_threshold():
    assert _passes("disparate_impact_ratio", 0.70) is False


def test_passes_equalized_odds_below_threshold():
    assert _passes("equalized_odds_diff", 0.08) is True


def test_threshold_dict_has_all_metrics():
    expected = {
        "demographic_parity_diff", "disparate_impact_ratio",
        "equalized_odds_diff", "equal_opportunity_diff",
        "calibration_error_diff",
    }
    assert set(THRESHOLDS.keys()) == expected


# ── DB fixture with subgroup predictions ─────────────────────────────────────

@pytest.fixture
def biased_db(tmp_path):
    """
    DB seeded with two subgroups that have clearly different
    predicted positive rates — Male: 0.40, Female: 0.15.
    """
    db_path = tmp_path / "metrics_test.db"
    with DatabaseConnection(db_path) as db:
        db.execute("INSERT INTO datasets (name, target_column) VALUES ('d', 'income')")
        db.execute("INSERT INTO experiments (dataset_id, model_name) VALUES (1, 'logistic_regression')")

        # Subgroups
        for val, pos_rate, split in [("Male", 0.40, "test"), ("Female", 0.15, "test")]:
            db.execute(
                "INSERT INTO subgroups (dataset_id, attribute, value, split, size, positive_rate) "
                "VALUES (1, 'sex', ?, ?, 500, ?)",
                (val, split, pos_rate),
            )

        # Subgroup predictions — Male high rate, Female low rate
        db.execute(
            "INSERT INTO subgroup_predictions "
            "(experiment_id, subgroup_id, n_samples, n_positive_pred, "
            "n_true_positive, n_false_positive, n_true_negative, n_false_negative, "
            "predicted_pos_rate, tpr, fpr) "
            "VALUES (1, 1, 500, 200, 160, 40, 260, 40, 0.40, 0.80, 0.13)"
        )
        db.execute(
            "INSERT INTO subgroup_predictions "
            "(experiment_id, subgroup_id, n_samples, n_positive_pred, "
            "n_true_positive, n_false_positive, n_true_negative, n_false_negative, "
            "predicted_pos_rate, tpr, fpr) "
            "VALUES (1, 2, 500, 75, 55, 20, 400, 25, 0.15, 0.69, 0.05)"
        )
    with DatabaseConnection(db_path) as db:
        yield db


@pytest.fixture
def fair_db(tmp_path):
    """DB where both subgroups have equal prediction rates."""
    db_path = tmp_path / "fair_test.db"
    with DatabaseConnection(db_path) as db:
        db.execute("INSERT INTO datasets (name, target_column) VALUES ('d', 'income')")
        db.execute("INSERT INTO experiments (dataset_id, model_name) VALUES (1, 'logistic_regression')")
        for i, (val, pos_rate) in enumerate([("Male", 0.30), ("Female", 0.28)], start=1):
            db.execute(
                "INSERT INTO subgroups (dataset_id, attribute, value, split, size, positive_rate) "
                "VALUES (1, 'sex', ?, 'test', 500, ?)",
                (val, pos_rate),
            )
            db.execute(
                "INSERT INTO subgroup_predictions "
                "(experiment_id, subgroup_id, n_samples, n_positive_pred, "
                "n_true_positive, n_false_positive, n_true_negative, n_false_negative, "
                "predicted_pos_rate, tpr, fpr) "
                f"VALUES (1, {i}, 500, 150, 120, 30, 320, 30, ?, 0.80, 0.09)",
                (pos_rate,),
            )
    with DatabaseConnection(db_path) as db:
        yield db


# ── compute_for_attribute tests ───────────────────────────────────────────────

def test_biased_db_produces_failing_dp(biased_db):
    engine = FairnessMetricsEngine()
    results = engine.compute_for_attribute(biased_db, 1, "sex")
    dp = next(r for r in results if r["metric_name"] == "demographic_parity_diff")
    assert dp["passes_threshold"] == 0   # 0.25 gap >> 0.10 threshold


def test_biased_db_di_ratio_fails(biased_db):
    engine = FairnessMetricsEngine()
    results = engine.compute_for_attribute(biased_db, 1, "sex")
    di = next(r for r in results if r["metric_name"] == "disparate_impact_ratio")
    assert di["value"] == pytest.approx(0.15 / 0.40, abs=0.01)
    assert di["passes_threshold"] == 0   # 0.375 < 0.80


def test_fair_db_all_metrics_pass(fair_db):
    engine = FairnessMetricsEngine()
    results = engine.compute_for_attribute(fair_db, 1, "sex")
    failing = [r for r in results if r["passes_threshold"] == 0]
    assert failing == [], f"Expected all metrics to pass, got: {failing}"


def test_results_have_required_keys(biased_db):
    engine = FairnessMetricsEngine()
    results = engine.compute_for_attribute(biased_db, 1, "sex")
    required = {
        "experiment_id", "attribute", "metric_name", "value",
        "reference_group", "comparison_group",
        "passes_threshold", "threshold_used",
    }
    for r in results:
        assert required.issubset(set(r.keys()))


def test_five_metrics_per_comparison(biased_db):
    engine = FairnessMetricsEngine()
    results = engine.compute_for_attribute(biased_db, 1, "sex")
    # 2 groups → 1 comparison → 5 metrics
    assert len(results) == 5


# ── compute_all + DB persistence tests ───────────────────────────────────────

def test_compute_all_stores_rows(biased_db):
    engine = FairnessMetricsEngine()
    count = engine.compute_all(biased_db, 1, ["sex"])
    assert count == 5
    rows = biased_db.fetchall("SELECT * FROM fairness_metrics")
    assert len(rows) == 5


def test_compute_all_is_idempotent(biased_db):
    engine = FairnessMetricsEngine()
    engine.compute_all(biased_db, 1, ["sex"])
    engine.compute_all(biased_db, 1, ["sex"])
    rows = biased_db.fetchall("SELECT * FROM fairness_metrics")
    assert len(rows) == 5   # cleared and re-inserted, not duplicated


def test_get_failing_metrics(biased_db):
    engine = FairnessMetricsEngine()
    engine.compute_all(biased_db, 1, ["sex"])
    failing = engine.get_failing_metrics(biased_db, 1)
    assert len(failing) > 0
    for f in failing:
        assert "metric_name" in f
        assert "value" in f
