"""
cli.py — ML Fairness Auditor end-to-end pipeline CLI

Commands
--------
    python cli.py download      Download + cache UCI Adult dataset
    python cli.py train         Train all 3 classifiers, store results
    python cli.py audit         Run fairness metrics across all subgroups
    python cli.py significance  Run statistical significance tests
    python cli.py report        Print full bias audit report
    python cli.py charts        Generate matplotlib charts → reports/output/
    python cli.py export        Export fairness metrics to CSV
    python cli.py status        Show DB table row counts
    python cli.py run           Full pipeline: download→train→audit→report
"""

import sys
import click
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection, DEFAULT_DB_PATH
from data.loader import load_adult, SENSITIVE_ATTRIBUTES
from data.preprocessor import Preprocessor
from models.trainer import ModelTrainer
from models.evaluator import ModelEvaluator
from fairness.auditor import FairnessAuditor
from fairness.statistical import SignificanceTester
from reports.bias_report import print_bias_report, export_csv
from reports.chart_generator import generate_all_charts


# ── Shared state (written by download, read by train) ─────────────────────────
# We persist X/y in npz to avoid re-downloading between CLI calls.
import numpy as np
CACHE_PATH = PROJECT_ROOT / "data" / "preprocessed.npz"
META_CACHE = PROJECT_ROOT / "data" / "meta_test.csv"


def _save_preprocessed(X_train, X_test, y_train, y_test, meta_test):
    import pandas as pd
    np.savez_compressed(CACHE_PATH,
                        X_train=X_train, X_test=X_test,
                        y_train=y_train, y_test=y_test)
    meta_test.to_csv(META_CACHE, index=False)


def _load_preprocessed():
    import pandas as pd
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            "No preprocessed data found. Run `python cli.py download` first."
        )
    data = np.load(CACHE_PATH)
    meta_test = pd.read_csv(META_CACHE)
    return (data["X_train"], data["X_test"],
            data["y_train"], data["y_test"], meta_test)


# ── CLI ────────────────────────────────────────────────────────────────────────

@click.group()
@click.option("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path")
@click.pass_context
def cli(ctx, db):
    """ML Fairness Auditor — bias measurement pipeline for Adult Income dataset."""
    ctx.ensure_object(dict)
    ctx.obj["db_path"] = Path(db)


@cli.command()
@click.pass_context
def download(ctx):
    """Download and preprocess the UCI Adult dataset."""
    db_path = ctx.obj["db_path"]
    if db_path.exists():
        db_path.unlink()

    click.echo("[download] Loading Adult Income dataset...")
    df = load_adult()

    prep = Preprocessor()
    X_train, X_test, y_train, y_test, meta_train, meta_test = prep.fit_transform(df)
    click.echo(f"  X_train: {X_train.shape} | X_test: {X_test.shape}")

    with DatabaseConnection(db_path) as db:
        dataset_id = prep.save_dataset_metadata(
            db, df, X_train, X_test, meta_train, meta_test
        )

    _save_preprocessed(X_train, X_test, y_train, y_test, meta_test)
    click.echo(f"[download] Done. Dataset ID={dataset_id}")


@cli.command()
@click.pass_context
def train(ctx):
    """Train Logistic Regression, Random Forest, and Gradient Boosting."""
    db_path = ctx.obj["db_path"]
    X_train, X_test, y_train, y_test, meta_test = _load_preprocessed()

    with DatabaseConnection(db_path) as db:
        ds = db.fetchone("SELECT id FROM datasets LIMIT 1")
        if not ds:
            click.echo("No dataset found. Run `python cli.py download` first.")
            return
        dataset_id = ds["id"]

        trainer   = ModelTrainer(dataset_id=dataset_id)
        evaluator = ModelEvaluator()

        click.echo("[train] Training models...")
        trained = trainer.train_all(db, X_train, y_train)

        click.echo("[train] Evaluating models...")
        for model_name, (estimator, exp_id) in trained.items():
            metrics = evaluator.evaluate(
                db, exp_id, estimator, X_train, X_test, y_train, y_test
            )
            evaluator.evaluate_subgroups(
                db, exp_id, dataset_id, estimator, X_test, y_test, meta_test
            )
            click.echo(
                f"  {model_name}: AUC={metrics['roc_auc']:.4f}  "
                f"F1={metrics['f1']:.4f}  Acc={metrics['accuracy']:.4f}"
            )
    click.echo("[train] Done.")


@cli.command()
@click.pass_context
def audit(ctx):
    """Run fairness metrics across all models and sensitive attributes."""
    db_path = ctx.obj["db_path"]
    with DatabaseConnection(db_path) as db:
        auditor = FairnessAuditor()
        click.echo("[audit] Running fairness metrics...")
        results = auditor.audit_all(db)
        scorecard = auditor.fairness_scorecard(db)

    click.echo("[audit] Fairness scorecard:")
    for _, row in scorecard.iterrows():
        click.echo(
            f"  {row['model_name']}: {row['pass_rate']}% "
            f"({int(row['passed'])}/{int(row['total_metrics'])} checks passed)"
        )


@cli.command()
@click.pass_context
def significance(ctx):
    """Run chi-square and z-tests for statistical significance of bias gaps."""
    db_path = ctx.obj["db_path"]
    with DatabaseConnection(db_path) as db:
        experiments = db.fetchall("SELECT id, model_name FROM experiments")
        tester = SignificanceTester()
        for exp in experiments:
            count = tester.run_all(db, exp["id"], SENSITIVE_ATTRIBUTES)
            gaps  = tester.get_significant_gaps(db, exp["id"])
            click.echo(
                f"  [{exp['model_name']}] {count} tests, "
                f"{len(gaps)} significant gaps"
            )
    click.echo("[significance] Done.")


@cli.command()
@click.pass_context
def report(ctx):
    """Print the full bias audit report."""
    db_path = ctx.obj["db_path"]
    with DatabaseConnection(db_path) as db:
        print_bias_report(db)


@cli.command()
@click.pass_context
def charts(ctx):
    """Generate matplotlib charts to reports/output/."""
    db_path = ctx.obj["db_path"]
    with DatabaseConnection(db_path) as db:
        outputs = generate_all_charts(db)
    click.echo(f"[charts] {len(outputs)} charts saved:")
    for p in outputs:
        click.echo(f"  {p}")


@cli.command("export")
@click.option("--out", default="bias_report.csv", show_default=True)
@click.pass_context
def export_cmd(ctx, out):
    """Export full fairness metrics table to CSV."""
    db_path = ctx.obj["db_path"]
    with DatabaseConnection(db_path) as db:
        n = export_csv(db, out)
    click.echo(f"[export] {n} rows exported to {out}")


@cli.command()
@click.pass_context
def status(ctx):
    """Show row counts for all DB tables."""
    db_path = ctx.obj["db_path"]
    tables = [
        "datasets", "subgroups", "experiments", "model_metrics",
        "subgroup_predictions", "fairness_metrics", "significance_tests",
    ]
    with DatabaseConnection(db_path) as db:
        click.echo(f"Database: {db_path}")
        for t in tables:
            row = db.fetchone(f"SELECT COUNT(*) as c FROM {t}")
            click.echo(f"  {t:<28} {row['c']}")


@cli.command()
@click.pass_context
@click.pass_context
def run(ctx):
    """Full pipeline: download → train → audit → significance → report."""
    ctx.invoke(download)
    ctx.invoke(train)
    ctx.invoke(audit)
    ctx.invoke(significance)
    ctx.invoke(report)


if __name__ == "__main__":
    cli()
