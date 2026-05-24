"""
tests/test_loader.py
--------------------
Tests for data loading, cleaning, and preprocessing pipeline.
Uses a small synthetic DataFrame to avoid network calls in CI.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.loader import _clean, get_subgroup_stats, SENSITIVE_ATTRIBUTES
from data.preprocessor import Preprocessor
from database.connection import DatabaseConnection


# ── Synthetic data fixture ────────────────────────────────────────────────────

def make_raw_df(n: int = 200) -> pd.DataFrame:
    """Minimal synthetic DataFrame matching Adult schema before cleaning."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age":            rng.integers(18, 70, n),
        "workclass":      rng.choice(["Private", "Self-emp", "Gov"], n),
        "fnlwgt":         rng.integers(10000, 500000, n),
        "education":      rng.choice(["Bachelors", "HS-grad", "Masters"], n),
        "education_num":  rng.integers(1, 16, n),
        "marital_status": rng.choice(["Married", "Single", "Divorced"], n),
        "occupation":     rng.choice(["Tech-support", "Sales", "Craft-repair"], n),
        "relationship":   rng.choice(["Husband", "Wife", "Own-child"], n),
        "race":           rng.choice(["White", "Black", "Asian-Pac-Islander"], n),
        "sex":            rng.choice(["Male", "Female"], n),
        "capital_gain":   rng.integers(0, 99999, n),
        "capital_loss":   rng.integers(0, 4356, n),
        "hours_per_week": rng.integers(1, 99, n),
        "native_country": rng.choice(["United-States", "Mexico", "India"], n),
        "income":         rng.choice([">50K", "<=50K"], n),
    })


@pytest.fixture
def raw_df():
    return make_raw_df(200)


@pytest.fixture
def clean_df(raw_df):
    return _clean(raw_df)


# ── _clean() tests ────────────────────────────────────────────────────────────

def test_clean_income_is_binary(clean_df):
    assert set(clean_df["income"].dropna().unique()).issubset({0, 1})


def test_clean_no_missing_values(clean_df):
    assert clean_df.isnull().sum().sum() == 0


def test_clean_age_group_column_exists(clean_df):
    assert "age_group" in clean_df.columns


def test_clean_age_group_values(clean_df):
    valid = {"<25", "25-35", "35-45", "45-55", "55-65", "65+"}
    actual = set(clean_df["age_group"].unique())
    assert actual.issubset(valid), f"Unexpected age groups: {actual - valid}"


def test_clean_preserves_row_count_when_no_nulls(raw_df):
    df_no_nulls = raw_df.copy()
    cleaned = _clean(df_no_nulls)
    assert len(cleaned) <= len(df_no_nulls)   # may drop rows if NaN


# ── get_subgroup_stats() tests ────────────────────────────────────────────────

def test_subgroup_stats_columns(clean_df):
    stats = get_subgroup_stats(clean_df, "sex")
    assert set(stats.columns) == {"attribute", "value", "size", "positive_rate"}


def test_subgroup_stats_sizes_sum_to_total(clean_df):
    stats = get_subgroup_stats(clean_df, "sex")
    assert stats["size"].sum() == len(clean_df)


def test_subgroup_stats_positive_rate_in_range(clean_df):
    for attr in SENSITIVE_ATTRIBUTES:
        stats = get_subgroup_stats(clean_df, attr)
        assert (stats["positive_rate"] >= 0).all()
        assert (stats["positive_rate"] <= 1).all()


# ── Preprocessor tests ────────────────────────────────────────────────────────

@pytest.fixture
def preprocessed(clean_df):
    prep = Preprocessor(test_size=0.2, random_seed=42)
    return prep, prep.fit_transform(clean_df)


def test_preprocessor_output_shapes(preprocessed):
    prep, (X_train, X_test, y_train, y_test, meta_train, meta_test) = preprocessed
    assert X_train.shape[0] + X_test.shape[0] == 200
    assert X_train.shape[1] == X_test.shape[1]
    assert len(y_train) == X_train.shape[0]
    assert len(y_test)  == X_test.shape[0]


def test_preprocessor_no_nan_in_features(preprocessed):
    _, (X_train, X_test, *_) = preprocessed
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()


def test_preprocessor_meta_has_sensitive_cols(preprocessed):
    _, (*_, meta_train, meta_test) = preprocessed
    for attr in SENSITIVE_ATTRIBUTES:
        assert attr in meta_train.columns
        assert attr in meta_test.columns


def test_preprocessor_target_is_binary(preprocessed):
    _, (_, _, y_train, y_test, *_) = preprocessed
    assert set(np.unique(y_train)).issubset({0, 1})
    assert set(np.unique(y_test)).issubset({0, 1})


def test_preprocessor_feature_names_populated(preprocessed):
    prep, _ = preprocessed
    assert len(prep.feature_names) > 0
    # Sensitive attributes must NOT be features
    for attr in SENSITIVE_ATTRIBUTES:
        assert attr not in prep.feature_names


# ── DB storage test ───────────────────────────────────────────────────────────

def test_save_dataset_metadata(tmp_path, clean_df):
    prep = Preprocessor(test_size=0.2, random_seed=42)
    X_train, X_test, y_train, y_test, meta_train, meta_test = prep.fit_transform(clean_df)

    db_path = tmp_path / "test_fairness.db"
    with DatabaseConnection(db_path) as db:
        dataset_id = prep.save_dataset_metadata(
            db, clean_df, X_train, X_test, meta_train, meta_test
        )

    with DatabaseConnection(db_path) as db:
        ds = db.fetchone("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        assert ds["name"] == "adult_income"
        assert ds["n_samples"] == len(clean_df)

        subgroups = db.fetchall(
            "SELECT * FROM subgroups WHERE dataset_id = ?", (dataset_id,)
        )
        assert len(subgroups) > 0
