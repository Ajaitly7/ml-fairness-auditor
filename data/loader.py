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
from sklearn.datasets import fetch_openml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR  = PROJECT_ROOT / "data" / "raw"
CACHE_CSV = DATA_DIR / "adult_openml.csv"

SENSITIVE_ATTRIBUTES = ["sex", "race", "age_group"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column types and create age_group bins."""
    # Normalize hyphenated column names → underscores (OpenML uses hyphens)
    df.columns = [c.replace("-", "_") for c in df.columns]

    # Ensure age is numeric
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    # Normalize target column (may come as category or string)
    target = df["income"].astype(str).str.strip().str.rstrip(".")
    df["income"] = target.map(lambda x: 1 if ">50K" in x else 0)

    # Standardize sex / race labels
    for col in ["sex", "race", "workclass", "occupation",
                "marital_status", "relationship", "native_country"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Drop rows with missing values
    df = df.dropna().reset_index(drop=True)

    # Age group bins for subgroup analysis
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=["<25", "25-35", "35-45", "45-55", "55-65", "65+"],
    ).astype(str)

    return df


def load_adult(use_cache: bool = True) -> pd.DataFrame:
    """
    Load the Adult Income dataset via sklearn's fetch_openml (OpenML ID 1590).
    Caches locally to data/raw/adult_openml.csv after first download.
    Returns a cleaned DataFrame with all columns plus 'age_group'.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_CSV.exists() and use_cache:
        print(f"  Loading from cache: {CACHE_CSV}")
        df = pd.read_csv(CACHE_CSV)
    else:
        print("  Fetching Adult dataset via sklearn fetch_openml (OpenML ID 1590)...")
        dataset = fetch_openml(data_id=1590, as_frame=True, parser="auto")
        df = dataset.frame.copy()
        # fetch_openml uses 'class' as the target column name
        if "class" in df.columns:
            df = df.rename(columns={"class": "income"})
        df.to_csv(CACHE_CSV, index=False)
        print(f"  Cached to {CACHE_CSV}")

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
