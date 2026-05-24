"""
reports/chart_generator.py
--------------------------
Generates matplotlib charts saved to reports/output/.

Charts produced
---------------
1. model_accuracy_comparison.png  — bar chart of test-split metrics
2. demographic_parity_{attr}.png  — per-attribute DP diff across models
3. fairness_scorecard.png         — stacked bar: pass vs fail per model
4. subgroup_tpr_{attr}.png        — TPR per subgroup per model
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection
from fairness.auditor import FairnessAuditor

OUTPUT_DIR = PROJECT_ROOT / "reports" / "output"

MODEL_COLORS = {
    "logistic_regression": "#4C72B0",
    "random_forest":       "#DD8452",
    "gradient_boosting":   "#55A868",
}
PASS_COLOR = "#2ecc71"
FAIL_COLOR = "#e74c3c"


def _ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def plot_model_accuracy(db: DatabaseConnection) -> Path:
    """Bar chart comparing accuracy, F1, and ROC-AUC across models."""
    rows = db.fetchall(
        """
        SELECT e.model_name, mm.accuracy, mm.f1, mm.roc_auc
        FROM model_metrics mm
        JOIN experiments e ON e.id = mm.experiment_id
        WHERE mm.split = 'test'
        ORDER BY mm.roc_auc DESC
        """
    )
    if not rows:
        return None

    df = pd.DataFrame([dict(r) for r in rows])
    metrics = ["accuracy", "f1", "roc_auc"]
    labels  = ["Accuracy", "F1 Score", "ROC-AUC"]

    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, row in df.iterrows():
        color = MODEL_COLORS.get(row["model_name"], f"C{i}")
        vals  = [row[m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=row["model_name"],
               color=color, alpha=0.85)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Test Set)")
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out = _ensure_output_dir() / "model_accuracy_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_demographic_parity(db: DatabaseConnection, attribute: str) -> Path:
    """Grouped bar chart of demographic parity diff per model."""
    rows = db.fetchall(
        """
        SELECT e.model_name, fm.comparison_group, fm.value
        FROM fairness_metrics fm
        JOIN experiments e ON e.id = fm.experiment_id
        WHERE fm.attribute    = ?
          AND fm.metric_name  = 'demographic_parity_diff'
        ORDER BY e.model_name, fm.comparison_group
        """,
        (attribute,),
    )
    if not rows:
        return None

    df = pd.DataFrame([dict(r) for r in rows])
    groups  = df["comparison_group"].unique()
    models  = df["model_name"].unique()
    x       = np.arange(len(groups))
    width   = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(models):
        subset = df[df["model_name"] == model].set_index("comparison_group")
        vals   = [subset.loc[g, "value"] if g in subset.index else 0.0
                  for g in groups]
        color  = MODEL_COLORS.get(model, f"C{i}")
        ax.bar(x + i * width, vals, width, label=model,
               color=color, alpha=0.85)

    ax.axhline(0.10, color="red", linestyle="--", linewidth=1.2,
               label="Fairness threshold (0.10)")
    ax.set_xlabel(f"{attribute} group")
    ax.set_ylabel("Demographic Parity Difference")
    ax.set_title(f"Demographic Parity by {attribute.title()} — All Models")
    ax.set_xticks(x + width)
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out = _ensure_output_dir() / f"demographic_parity_{attribute}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_fairness_scorecard(db: DatabaseConnection) -> Path:
    """Stacked horizontal bar showing pass/fail counts per model."""
    auditor = FairnessAuditor()
    scorecard = auditor.fairness_scorecard(db)
    if scorecard.empty:
        return None

    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(scorecard))

    ax.barh(y, scorecard["passed"], color=PASS_COLOR,
            alpha=0.85, label="Pass")
    ax.barh(y, scorecard["failed"], left=scorecard["passed"],
            color=FAIL_COLOR, alpha=0.85, label="Fail")

    for i, row in scorecard.reset_index(drop=True).iterrows():
        ax.text(row["passed"] / 2, i,
                str(int(row["passed"])), va="center", ha="center",
                fontsize=9, color="white", fontweight="bold")
        if row["failed"] > 0:
            ax.text(row["passed"] + row["failed"] / 2, i,
                    str(int(row["failed"])), va="center", ha="center",
                    fontsize=9, color="white", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(scorecard["model_name"])
    ax.set_xlabel("Number of Fairness Metrics")
    ax.set_title("Fairness Scorecard — Pass vs Fail per Model")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    out = _ensure_output_dir() / "fairness_scorecard.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_subgroup_tpr(db: DatabaseConnection, attribute: str) -> Path:
    """Grouped bar chart of TPR per subgroup per model."""
    rows = db.fetchall(
        """
        SELECT e.model_name, sg.value, sp.tpr
        FROM subgroup_predictions sp
        JOIN subgroups sg ON sg.id = sp.subgroup_id
        JOIN experiments e ON e.id = sp.experiment_id
        WHERE sg.attribute = ? AND sg.split = 'test'
        ORDER BY e.model_name, sg.value
        """,
        (attribute,),
    )
    if not rows:
        return None

    df      = pd.DataFrame([dict(r) for r in rows])
    groups  = sorted(df["value"].unique())
    models  = df["model_name"].unique()
    x       = np.arange(len(groups))
    width   = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(models):
        subset = df[df["model_name"] == model].set_index("value")
        vals   = [float(subset.loc[g, "tpr"]) if g in subset.index else 0.0
                  for g in groups]
        color  = MODEL_COLORS.get(model, f"C{i}")
        ax.bar(x + i * width, vals, width, label=model,
               color=color, alpha=0.85)

    ax.set_xlabel(f"{attribute} group")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(f"TPR by {attribute.title()} — All Models")
    ax.set_xticks(x + width)
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out = _ensure_output_dir() / f"subgroup_tpr_{attribute}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_all_charts(
    db: DatabaseConnection,
    attributes: List[str] = None,
) -> List[Path]:
    """Generate all charts and return list of output file paths."""
    if attributes is None:
        from data.loader import SENSITIVE_ATTRIBUTES
        attributes = SENSITIVE_ATTRIBUTES

    outputs = []
    out = plot_model_accuracy(db)
    if out:
        outputs.append(out)

    for attr in attributes:
        out = plot_demographic_parity(db, attr)
        if out:
            outputs.append(out)
        out = plot_subgroup_tpr(db, attr)
        if out:
            outputs.append(out)

    out = plot_fairness_scorecard(db)
    if out:
        outputs.append(out)

    return outputs
