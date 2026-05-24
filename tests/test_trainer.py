"""
tests/test_trainer.py
---------------------
Tests for ModelTrainer and ModelEvaluator using a small synthetic dataset.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection
from models.trainer import ModelTrainer, DEFAULT_PARAMS
from models.evaluator import ModelEvaluator


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_dataset():
    """100-sample binary classification problem."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 10))
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    return X[:80], X[80:], y[:80], y[80:]


@pytest.fixture
def tiny_meta():
    rng = np.random.default_rng(0)
    n_test = 20
    return pd.DataFrame({
        "sex":       rng.choice(["Male", "Female"], n_test),
        "race":      rng.choice(["White", "Black"], n_test),
        "age_group": rng.choice(["25-35", "35-45"], n_test),
    })


@pytest.fixture
def db_with_dataset(tmp_path):
    db_path = tmp_path / "trainer_test.db"
    with DatabaseConnection(db_path) as db:
        db.execute(
            "INSERT INTO datasets (name, target_column) VALUES ('test_ds', 'income')"
        )
    with DatabaseConnection(db_path) as db:
        yield db, 1   # dataset_id=1


# ── ModelTrainer tests ────────────────────────────────────────────────────────

def test_train_one_logistic_regression(db_with_dataset, tiny_dataset):
    db, dataset_id = db_with_dataset
    X_train, _, y_train, _ = tiny_dataset
    trainer = ModelTrainer(dataset_id=dataset_id)
    est, exp_id = trainer.train_one(db, "logistic_regression", X_train, y_train)
    assert exp_id > 0
    assert hasattr(est, "predict")


def test_train_one_random_forest(db_with_dataset, tiny_dataset):
    db, dataset_id = db_with_dataset
    X_train, _, y_train, _ = tiny_dataset
    trainer = ModelTrainer(dataset_id=dataset_id)
    est, exp_id = trainer.train_one(db, "random_forest", X_train, y_train)
    assert exp_id > 0


def test_train_one_gradient_boosting(db_with_dataset, tiny_dataset):
    db, dataset_id = db_with_dataset
    X_train, _, y_train, _ = tiny_dataset
    trainer = ModelTrainer(dataset_id=dataset_id)
    est, exp_id = trainer.train_one(db, "gradient_boosting", X_train, y_train)
    assert exp_id > 0


def test_train_all_returns_three_models(db_with_dataset, tiny_dataset):
    db, dataset_id = db_with_dataset
    X_train, _, y_train, _ = tiny_dataset
    trainer = ModelTrainer(dataset_id=dataset_id)
    results = trainer.train_all(db, X_train, y_train)
    assert set(results.keys()) == set(DEFAULT_PARAMS.keys())


def test_experiment_rows_stored(db_with_dataset, tiny_dataset):
    db, dataset_id = db_with_dataset
    X_train, _, y_train, _ = tiny_dataset
    trainer = ModelTrainer(dataset_id=dataset_id)
    trainer.train_all(db, X_train, y_train)
    rows = db.fetchall("SELECT * FROM experiments")
    assert len(rows) == 3


def test_hyperparams_stored_as_json(db_with_dataset, tiny_dataset):
    import json
    db, dataset_id = db_with_dataset
    X_train, _, y_train, _ = tiny_dataset
    trainer = ModelTrainer(dataset_id=dataset_id)
    trainer.train_one(db, "logistic_regression", X_train, y_train)
    row = db.fetchone("SELECT hyperparams FROM experiments LIMIT 1")
    params = json.loads(row["hyperparams"])
    assert "max_iter" in params


# ── ModelEvaluator tests ──────────────────────────────────────────────────────

@pytest.fixture
def trained_experiment(db_with_dataset, tiny_dataset):
    db, dataset_id = db_with_dataset
    X_train, X_test, y_train, y_test = tiny_dataset
    trainer = ModelTrainer(dataset_id=dataset_id)
    est, exp_id = trainer.train_one(db, "logistic_regression", X_train, y_train)
    return db, exp_id, est, X_train, X_test, y_train, y_test


def test_evaluate_returns_metric_dict(trained_experiment):
    db, exp_id, est, X_train, X_test, y_train, y_test = trained_experiment
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(db, exp_id, est, X_train, X_test, y_train, y_test)
    for key in ("accuracy", "precision_score", "recall", "f1", "roc_auc"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0


def test_evaluate_stores_both_splits(trained_experiment):
    db, exp_id, est, X_train, X_test, y_train, y_test = trained_experiment
    evaluator = ModelEvaluator()
    evaluator.evaluate(db, exp_id, est, X_train, X_test, y_train, y_test)
    rows = db.fetchall(
        "SELECT split FROM model_metrics WHERE experiment_id = ?", (exp_id,)
    )
    splits = {r["split"] for r in rows}
    assert splits == {"train", "test"}


def test_evaluate_subgroups_stores_rows(
    trained_experiment, tiny_meta
):
    db, exp_id, est, X_train, X_test, y_train, y_test = trained_experiment
    dataset_id = 1

    # Insert subgroup rows for test split
    for attr in ["sex", "race", "age_group"]:
        for val in tiny_meta[attr].unique():
            db.execute(
                "INSERT OR IGNORE INTO subgroups "
                "(dataset_id, attribute, value, split, size) VALUES (?,?,?,?,?)",
                (dataset_id, attr, val, "test", int((tiny_meta[attr] == val).sum())),
            )
    db.commit()

    evaluator = ModelEvaluator()
    evaluator.evaluate_subgroups(
        db, exp_id, dataset_id, est, X_test, y_test, tiny_meta
    )

    rows = db.fetchall(
        "SELECT * FROM subgroup_predictions WHERE experiment_id = ?", (exp_id,)
    )
    assert len(rows) > 0


def test_subgroup_tpr_in_range(trained_experiment, tiny_meta):
    db, exp_id, est, X_train, X_test, y_train, y_test = trained_experiment
    dataset_id = 1

    for attr in ["sex", "race", "age_group"]:
        for val in tiny_meta[attr].unique():
            db.execute(
                "INSERT OR IGNORE INTO subgroups "
                "(dataset_id, attribute, value, split, size) VALUES (?,?,?,?,?)",
                (dataset_id, attr, val, "test", int((tiny_meta[attr] == val).sum())),
            )
    db.commit()

    evaluator = ModelEvaluator()
    evaluator.evaluate_subgroups(
        db, exp_id, dataset_id, est, X_test, y_test, tiny_meta
    )
    rows = db.fetchall(
        "SELECT tpr, fpr FROM subgroup_predictions WHERE experiment_id = ?",
        (exp_id,),
    )
    for row in rows:
        assert 0.0 <= row["tpr"] <= 1.0
        assert 0.0 <= row["fpr"] <= 1.0


def test_get_metrics_table(trained_experiment):
    db, exp_id, est, X_train, X_test, y_train, y_test = trained_experiment
    evaluator = ModelEvaluator()
    evaluator.evaluate(db, exp_id, est, X_train, X_test, y_train, y_test)
    df = evaluator.get_metrics_table(db)
    assert "model_name" in df.columns
    assert "roc_auc" in df.columns
    assert len(df) >= 1
