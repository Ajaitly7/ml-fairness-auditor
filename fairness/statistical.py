"""
fairness/statistical.py
-----------------------
Statistical significance tests for observed fairness gaps.

Tests
-----
chi_square
    Tests whether the distribution of predicted positives differs
    significantly across subgroups. Uses scipy-free implementation
    via numpy to avoid adding heavy dependencies.

proportion_z_test
    Two-proportion z-test comparing predicted positive rates between
    the reference group and each comparison group.

Results stored in the significance_tests table with p-value,
test statistic, and is_significant flag (p < alpha).
"""

from __future__ import annotations
import sys
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection


# ── Chi-square (scipy-free) ───────────────────────────────────────────────────

def _chi2_pvalue(statistic: float, df: int) -> float:
    """
    Approximate p-value for chi-square distribution using the
    regularized incomplete gamma function (scipy-free).
    Uses a simple numerical approximation sufficient for hypothesis testing.
    """
    # Use chi2 survival function approximation via normal approximation
    # for large df, or direct for df=1
    if df == 1:
        # Wilson-Hilferty approximation
        z = (statistic / df) ** (1/3)
        mu = 1 - 2 / (9 * df)
        sigma = math.sqrt(2 / (9 * df))
        z_score = (z - mu) / sigma
        # Standard normal survival function approximation
        p = _normal_sf(z_score)
    else:
        # General chi2 approximation via normal
        z_score = math.sqrt(2 * statistic) - math.sqrt(2 * df - 1)
        p = _normal_sf(z_score)
    return max(0.0, min(1.0, p))


def _normal_sf(z: float) -> float:
    """Standard normal survival function P(Z > z) — pure Python."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def chi_square_test(
    observed_pos: List[int],
    n_samples: List[int],
) -> Tuple[float, float]:
    """
    Chi-square test of independence for positive prediction counts.

    Parameters
    ----------
    observed_pos : positive prediction counts per group
    n_samples    : total sample counts per group

    Returns (statistic, p_value).
    """
    k = len(observed_pos)
    observed_neg = [n - p for n, p in zip(n_samples, observed_pos)]

    total_pos = sum(observed_pos)
    total_neg = sum(observed_neg)
    total     = sum(n_samples)

    if total == 0 or total_pos == 0 or total_neg == 0:
        return 0.0, 1.0

    statistic = 0.0
    for i in range(k):
        n_i = n_samples[i]
        exp_pos = n_i * total_pos / total
        exp_neg = n_i * total_neg / total
        if exp_pos > 0:
            statistic += (observed_pos[i] - exp_pos) ** 2 / exp_pos
        if exp_neg > 0:
            statistic += (observed_neg[i] - exp_neg) ** 2 / exp_neg

    df = k - 1
    p_value = _chi2_pvalue(statistic, df)
    return round(statistic, 4), round(p_value, 4)


def proportion_z_test(
    p1: float, n1: int,
    p2: float, n2: int,
) -> Tuple[float, float]:
    """
    Two-proportion z-test: H0: p1 == p2.

    Returns (z_statistic, two-tailed p_value).
    """
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0

    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))

    if se == 0:
        return 0.0, 1.0

    z = (p1 - p2) / se
    p_value = 2 * _normal_sf(abs(z))    # two-tailed
    return round(z, 4), round(p_value, 4)


# ── DB-backed significance tester ─────────────────────────────────────────────

class SignificanceTester:
    """
    Runs both tests for every experiment × attribute and stores
    results in the significance_tests table.
    """

    def run_all(
        self,
        db: DatabaseConnection,
        experiment_id: int,
        attributes: List[str],
        alpha: float = 0.05,
    ) -> int:
        """
        Run chi-square and proportion z-tests for all attributes.
        Returns number of test rows written.
        """
        db.execute(
            "DELETE FROM significance_tests WHERE experiment_id = ?",
            (experiment_id,),
        )

        total = 0
        for attr in attributes:
            rows = db.fetchall(
                """
                SELECT sp.n_samples, sp.n_positive_pred, sg.value
                FROM subgroup_predictions sp
                JOIN subgroups sg ON sg.id = sp.subgroup_id
                WHERE sp.experiment_id = ?
                  AND sg.attribute     = ?
                  AND sg.split         = 'test'
                ORDER BY sg.value
                """,
                (experiment_id, attr),
            )

            if len(rows) < 2:
                continue

            n_samples    = [r["n_samples"]      for r in rows]
            n_pos        = [r["n_positive_pred"] for r in rows]
            rates        = [p/n if n > 0 else 0.0 for p, n in zip(n_pos, n_samples)]

            # ── Chi-square across all groups ──────────────────────────────
            chi_stat, chi_p = chi_square_test(n_pos, n_samples)
            db.execute(
                """
                INSERT INTO significance_tests
                    (experiment_id, attribute, test_name, statistic, p_value,
                     is_significant, alpha)
                VALUES (?,?,?,?,?,?,?)
                """,
                (
                    experiment_id, attr, "chi_square",
                    chi_stat, chi_p, int(chi_p < alpha), alpha,
                ),
            )
            total += 1

            # ── Pairwise z-tests (ref = first group) ──────────────────────
            ref_rate, ref_n = rates[0], n_samples[0]
            ref_val = rows[0]["value"]

            for i in range(1, len(rows)):
                z_stat, z_p = proportion_z_test(
                    ref_rate, ref_n, rates[i], n_samples[i]
                )
                db.execute(
                    """
                    INSERT INTO significance_tests
                        (experiment_id, attribute, test_name, statistic, p_value,
                         is_significant, alpha)
                    VALUES (?,?,?,?,?,?,?)
                    """,
                    (
                        experiment_id, attr,
                        f"z_test_{ref_val}_vs_{rows[i]['value']}",
                        z_stat, z_p, int(z_p < alpha), alpha,
                    ),
                )
                total += 1

        db.commit()
        return total

    def get_significant_gaps(
        self, db: DatabaseConnection, experiment_id: int
    ) -> List[Dict]:
        rows = db.fetchall(
            """
            SELECT attribute, test_name, statistic, p_value
            FROM significance_tests
            WHERE experiment_id = ? AND is_significant = 1
            ORDER BY p_value
            """,
            (experiment_id,),
        )
        return [dict(r) for r in rows]
