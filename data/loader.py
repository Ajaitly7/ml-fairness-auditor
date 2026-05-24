"""
data/loader.py
--------------
Downloads and parses the UCI Adult Income dataset.

The Adult dataset is a canonical fairness benchmark:
  - 48,842 samples, 14 features
  - Binary target: income >50K or <=50K
  - Sensitive attributes: sex, race, age
  - Source: https://archive.ics.uci.edu/ml/datasets/adult

Downloads train (adult.data) and test (adult.test) splits from UCI,
merges them, and returns a cleaned pandas DataFrame.
"""

import sys
import urllib.request
from pathlib import Path
from typing import Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "raw"

TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
TEST_URL  = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

SENSITIVE_ATTRIBUTES = ["sex", "race", "age_group"]


def _download(url: str, dest: Path) -> None:
    print(f"  Downloading {url} → {dest.name}")
    urllib.request.urlretrieve(url, dest)


def _load_raw(path: Path, skip_rows: int = 0) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        names=COLUMNS,
        skiprows=skip_rows,
        skipinitialspace=True,
        na_values="?",
    )
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())

    # Normalize target: '>50K.' and '>50K' → 1, '<=50K.' and '<=50K' → 0
    df["income"] = df["income"].str.rstrip(".").map({">50K": 1, "<=50K": 0})

    # Drop rows with any missing values
    df = df.dropna().reset_index(drop=True)

    # Create age group bins for subgroup analysis
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=["<25", "25-35", "35-45", "45-55", "55-65", "65+"],
    ).astype(str)

    return df


def load_adult(use_cache: bool = True) -> pd.DataFrame:
    """
    Download (or load from cache) the Adult Income dataset.
    Returns a cleaned DataFrame with all original columns plus 'age_group'.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "adult.data"
    test_path  = DATA_DIR / "adult.test"

    if not train_path.exists() or not use_cache:
        _download(TRAIN_URL, train_path)
    if not test_path.exists() or not use_cache:
        _download(TEST_URL, test_path)

    train_df = _load_raw(train_path, skip_rows=0)
    test_df  = _load_raw(test_path,  skip_rows=1)   # test file has a header row

    df = pd.concat([train_df, test_df], ignore_index=True)
    df = _clean(df)

    print(f"  Loaded {len(df):,} samples, {len(df.columns)} columns")
    return df


def get_subgroup_stats(
    df: pd.DataFrame,
    attribute: str,
    target_col: str = "income",
) -> pd.DataFrame:
    """
    Compute size and positive_rate for each value of a sensitive attribute.
    Returns a DataFrame with columns: attribute, value, size, positive_rate.
    """
    stats = (
        df.groupby(attribute)[target_col]
        .agg(size="count", positive_rate="mean")
        .reset_index()
        .rename(columns={attribute: "value"})
    )
    stats.insert(0, "attribute", attribute)
    return stats
