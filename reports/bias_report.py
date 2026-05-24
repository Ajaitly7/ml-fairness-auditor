"""
reports/bias_report.py
----------------------
Generates the full bias audit report as a rich terminal table
and exports a CSV summary.
"""

from __future__ import annotations
import csv
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection
from fairness.auditor import FairnessAuditor
from fairness.statistical import SignificanceTester

try:
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text
    from rich import box
    RICH = True
except ImportError:
    RICH = False

console = Console() if RICH else None

STATUS_COLOR = {"Pass": "green", "Fail": "bold red"}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest":       "Random Forest",
    "gradient_boosting":   "Gradient Boosting",
}


def _fmt(val: float) -> str:
    return f"{val:.4f}"


def print_model_metrics(db: DatabaseConnection) -> None:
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
    if RICH:
        t = Table(title="Model Performance (Test Set)", box=box.ROUNDED)
        t.add_column("Model",     style="bold cyan")
        t.add_column("Accuracy",  justify="right")
        t.add_column("Precision", justify="right")
        t.add_column("Recall",    justify="right")
        t.add_column("F1",        justify="right")
        t.add_column("ROC-AUC",   justify="right", style="bold")
        for r in rows:
            t.add_row(
                MODEL_LABELS.get(r["model_name"], r["model_name"]),
                _fmt(r["accuracy"]),   _fmt(r["precision_score"]),
                _fmt(r["recall"]),     _fmt(r["f1"]),
                Text(_fmt(r["roc_auc"]), style="bold green"),
            )
        console.print(t)
    else:
        print("\n=== Model Performance ===")
        for r in rows:
            print(f"  {r['model_name']}: AUC={r['roc_auc']:.4f}  "
                  f"F1={r['f1']:.4f}  Acc={r['accuracy']:.4f}")


def print_fairness_scorecard(db: DatabaseConnection) -> None:
    auditor   = FairnessAuditor()
    scorecard = auditor.fairness_scorecard(db)
    if scorecard.empty:
        return

    if RICH:
        t = Table(title="Fairness Scorecard", box=box.ROUNDED)
        t.add_column("Model",        style="bold")
        t.add_column("Total Checks", justify="right")
        t.add_column("Passed",       justify="right", style="green")
        t.add_column("Failed",       justify="right", style="bold red")
        t.add_column("Pass Rate",    justify="right")
        for _, row in scorecard.iterrows():
            rate_color = "green" if row["pass_rate"] >= 80 else "yellow" if row["pass_rate"] >= 60 else "bold red"
            t.add_row(
                MODEL_LABELS.get(row["model_name"], row["model_name"]),
                str(int(row["total_metrics"])),
                str(int(row["passed"])),
                str(int(row["failed"])),
                Text(f"{row['pass_rate']}%", style=rate_color),
            )
        console.print(t)
    else:
        print("\n=== Fairness Scorecard ===")
        for _, row in scorecard.iterrows():
            print(f"  {row['model_name']}: {row['pass_rate']}% pass rate "
                  f"({int(row['passed'])}/{int(row['total_metrics'])})")


def print_failing_metrics(db: DatabaseConnection) -> None:
    rows = db.fetchall(
        """
        SELECT e.model_name, fm.attribute, fm.metric_name,
               fm.value, fm.reference_group, fm.comparison_group,
               fm.threshold_used
        FROM fairness_metrics fm
        JOIN experiments e ON e.id = fm.experiment_id
        WHERE fm.passes_threshold = 0
        ORDER BY e.model_name, fm.attribute, ABS(fm.value) DESC
        """
    )
    if not rows:
        if RICH:
            console.print("[green]✓ All fairness checks passed across all models.[/green]")
        return

    if RICH:
        t = Table(title="Failing Fairness Checks", box=box.ROUNDED)
        t.add_column("Model",       style="bold")
        t.add_column("Attribute")
        t.add_column("Metric")
        t.add_column("Value",       justify="right", style="bold red")
        t.add_column("Threshold",   justify="right")
        t.add_column("Groups")
        for r in rows:
            t.add_row(
                MODEL_LABELS.get(r["model_name"], r["model_name"]),
                r["attribute"],
                r["metric_name"],
                _fmt(r["value"]),
                _fmt(r["threshold_used"]),
                f"{r['reference_group']} vs {r['comparison_group']}",
            )
        console.print(t)
    else:
        print("\n=== Failing Fairness Checks ===")
        for r in rows:
            print(f"  {r['model_name']} | {r['attribute']} | "
                  f"{r['metric_name']} = {r['value']:.4f} "
                  f"(threshold {r['threshold_used']})")


def print_significance_summary(db: DatabaseConnection) -> None:
    rows = db.fetchall(
        """
        SELECT e.model_name, st.attribute, st.test_name,
               st.statistic, st.p_value, st.is_significant
        FROM significance_tests st
        JOIN experiments e ON e.id = st.experiment_id
        WHERE st.is_significant = 1
        ORDER BY st.p_value
        LIMIT 15
        """
    )
    if not rows:
        return

    if RICH:
        t = Table(title="Statistically Significant Bias Gaps (p < 0.05)",
                  box=box.ROUNDED)
        t.add_column("Model",      style="bold")
        t.add_column("Attribute")
        t.add_column("Test")
        t.add_column("Statistic",  justify="right")
        t.add_column("p-value",    justify="right", style="bold red")
        for r in rows:
            t.add_row(
                MODEL_LABELS.get(r["model_name"], r["model_name"]),
                r["attribute"],
                r["test_name"],
                _fmt(r["statistic"]),
                _fmt(r["p_value"]),
            )
        console.print(t)


def export_csv(db: DatabaseConnection, path: str = "bias_report.csv") -> int:
    """Export full fairness metrics to CSV."""
    rows = db.fetchall(
        """
        SELECT e.model_name, fm.attribute, fm.metric_name,
               fm.value, fm.reference_group, fm.comparison_group,
               fm.passes_threshold, fm.threshold_used
        FROM fairness_metrics fm
        JOIN experiments e ON e.id = fm.experiment_id
        ORDER BY e.model_name, fm.attribute, fm.metric_name
        """
    )
    fields = [
        "model_name", "attribute", "metric_name", "value",
        "reference_group", "comparison_group",
        "passes_threshold", "threshold_used",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r))
    return len(rows)


def print_bias_report(db: DatabaseConnection) -> None:
    if RICH:
        console.rule("[bold cyan]ML Fairness Audit Report[/bold cyan]")
    print_model_metrics(db)
    print_fairness_scorecard(db)
    print_failing_metrics(db)
    print_significance_summary(db)
    if RICH:
        console.rule()
