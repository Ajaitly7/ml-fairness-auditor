"""
tests/test_auditor.py
---------------------
Tests for FairnessAuditor and SignificanceTester.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection
from fairness.auditor import FairnessAuditor
from fairness.statistical import (
    SignificanceTester, chi_square_test, proportion_z_test, _normal_sf
)


# ── Statistical function unit tests ──────────────────────────────────────────

def test_chi_square_identical_groups():
    """Identical groups should not be significant."""
    stat, p = chi_square_test([100, 100], [500, 500])
    assert stat == pytest.approx(0.0, abs=1e-6)
    assert p > 0.05


def test_chi_square_very_different_groups():
    """Extreme imbalance should be significant."""
    stat, p = chi_square_test([400, 50], [500, 500])
    assert stat > 10
    assert p < 0.05


def test_proportion_z_identical():
    z, p = proportion_z_test(0.30, 500, 0.30, 500)
    assert z == pytest.approx(0.0, abs=1e-4)
    assert p > 0.05


def test_proportion_z_large_difference():
    z, p = proportion_z_test(0.40, 500, 0.10, 500)
    assert abs(z) > 5
    assert p < 0.001


def test_proportion_z_two_tailed():
    """p-value should be same regardless of which group is reference."""
    _, p1 = proportion_z_test(0.40, 500, 0.10, 500)
    _, p2 = proportion_z_test(0.10, 500, 0.40, 500)
    assert p1 == pytest.approx(p2, abs=1e-4)


def test_normal_sf_at_zero():
    assert _normal_sf(0.0) == pytest.approx(0.5, abs=0.01)


def test_normal_sf_large_z():
    assert _normal_sf(5.0) < 1e-5


def test_chi_square_zero_samples():
    stat, p = chi_square_test([0, 0], [0, 0])
    assert stat == 0.0
    assert p == 1.0


# ── DB fixture ────────────────────────────────────────────────────────────────

@pytest.fixture
def audit_db(tmp_path):
    """DB with two models and biased subgroup predictions."""
    db_path = tmp_path / "audit_test.db"
    with DatabaseConnection(db_path) as db:
        db.execute("INSERT INTO datasets (name, target_column) VALUES ('d', 'income')")
        for model in ["logistic_regression", "random_forest"]:
            db.execute(
                "INSERT INTO experiments (dataset_id, model_name) VALUES (1, ?)",
                (model,),
            )

        # Subgroups: sex
        for i, (val, pos_rate) in enumerate(
            [("Male", 0.40), ("Female", 0.15)], start=1
        ):
            db.execute(
                "INSERT INTO subgroups (dataset_id, attribute, value, split, size, positive_rate) "
                "VALUES (1, 'sex', ?, 'test', 500, ?)",
                (val, pos_rate),
            )

        # Subgroup predictions for both experiments
        for exp_id in [1, 2]:
            db.execute(
                "INSERT INTO subgroup_predictions "
                "(experiment_id, subgroup_id, n_samples, n_positive_pred, "
                "n_true_positive, n_false_positive, n_true_negative, n_false_negative, "
                "predicted_pos_rate, tpr, fpr) "
                "VALUES (?, 1, 500, 200, 160, 40, 260, 40, 0.40, 0.80, 0.13)",
                (exp_id,),
            )
            db.execute(
                "INSERT INTO subgroup_predictions "
                "(experiment_id, subgroup_id, n_samples, n_positive_pred, "
                "n_true_positive, n_false_positive, n_true_negative, n_false_negative, "
                "predicted_pos_rate, tpr, fpr) "
                "VALUES (?, 2, 500, 75, 55, 20, 400, 25, 0.15, 0.69, 0.05)",
                (exp_id,),
            )
    with DatabaseConnection(db_path) as db:
        yield db


# ── FairnessAuditor tests ─────────────────────────────────────────────────────

def test_audit_all_processes_both_models(audit_db):
    auditor = FairnessAuditor(attributes=["sex"])
    results = auditor.audit_all(audit_db)
    assert set(results.keys()) == {"logistic_regression", "random_forest"}


def test_audit_all_writes_metrics(audit_db):
    auditor = FairnessAuditor(attributes=["sex"])
    auditor.audit_all(audit_db)
    rows = audit_db.fetchall("SELECT * FROM fairness_metrics")
    assert len(rows) > 0


def test_fairness_scorecard_has_pass_rate(audit_db):
    auditor = FairnessAuditor(attributes=["sex"])
    auditor.audit_all(audit_db)
    scorecard = auditor.fairness_scorecard(audit_db)
    assert "pass_rate" in scorecard.columns
    assert len(scorecard) == 2


def test_worst_bias_by_attribute_returns_failures(audit_db):
    auditor = FairnessAuditor(attributes=["sex"])
    auditor.audit_all(audit_db)
    df = auditor.worst_bias_by_attribute(audit_db)
    assert not df.empty
    assert "attribute" in df.columns


# ── SignificanceTester tests ──────────────────────────────────────────────────

def test_significance_tester_writes_rows(audit_db):
    tester = SignificanceTester()
    count = tester.run_all(audit_db, 1, ["sex"])
    assert count > 0
    rows = audit_db.fetchall(
        "SELECT * FROM significance_tests WHERE experiment_id = 1"
    )
    assert len(rows) == count


def test_significance_tester_is_idempotent(audit_db):
    tester = SignificanceTester()
    tester.run_all(audit_db, 1, ["sex"])
    tester.run_all(audit_db, 1, ["sex"])
    rows = audit_db.fetchall(
        "SELECT * FROM significance_tests WHERE experiment_id = 1"
    )
    # Should be same count after second run
    first_count = tester.run_all(audit_db, 1, ["sex"])
    rows_after = audit_db.fetchall(
        "SELECT * FROM significance_tests WHERE experiment_id = 1"
    )
    assert len(rows_after) == first_count


def test_biased_groups_are_significant(audit_db):
    tester = SignificanceTester()
    tester.run_all(audit_db, 1, ["sex"])
    gaps = tester.get_significant_gaps(audit_db, 1)
    assert len(gaps) > 0
    for g in gaps:
        assert g["p_value"] < 0.05


# ── Exact chi-square p-values ────────────────────────────────────────────────

from fairness.statistical import _chi2_pvalue


@pytest.mark.parametrize("df,critical", [
    (1, 3.841458820694124),
    (2, 5.991464547107979),
    (3, 7.814727903251178),
    (4, 9.487729036781154),
    (5, 11.070497693516351),
    (10, 18.307038053275146),
])
def test_chi2_pvalue_at_5pct_critical_values(df, critical):
    """At the textbook 5% critical value the p-value is exactly 0.05."""
    assert _chi2_pvalue(critical, df) == pytest.approx(0.05, abs=1e-9)


def test_chi2_pvalue_closed_forms():
    """df=2 has p = exp(-x/2); df=1 has p = erfc(sqrt(x/2))."""
    import math
    for x in (0.5, 2.0, 7.3):
        assert _chi2_pvalue(x, 2) == pytest.approx(math.exp(-x / 2), rel=1e-12)
        assert _chi2_pvalue(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2)), rel=1e-12)


def test_chi2_pvalue_zero_statistic_and_monotone():
    assert _chi2_pvalue(0.0, 3) == 1.0
    ps = [_chi2_pvalue(x, 3) for x in (0.5, 1, 2, 5, 10, 20)]
    assert ps == sorted(ps, reverse=True)
