"""
data/preprocessor.py
--------------------
Feature engineering, encoding, train/test split, and storage
of the Adult dataset into SQLite.

Features
--------
- Drops fnlwgt (administrative weight, not predictive)
- One-hot encodes categorical columns
- Scales continuous columns with StandardScaler
- Keeps sensitive attributes (sex, race, age_group) as separate
  columns for subgroup analysis — they are NOT used as model features
- Stores dataset metadata + subgroup stats into DB
"""

import json
import sys
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database.connection import DatabaseConnection
from data.loader import load_adult, get_subgroup_stats, SENSITIVE_ATTRIBUTES

# Columns dropped before model training
DROP_COLS   = ["fnlwgt", "education", "income"]   # education_num keeps the ordinal info
SENSITIVE   = ["sex", "race", "age_group", "native_country"]
TARGET_COL  = "income"

CATEGORICAL_COLS = [
    "workclass", "marital_status", "occupation",
    "relationship", "native_country",
    # OpenML hyphenated variants (normalized to underscore in loader)
]
CONTINUOUS_COLS = [
    "age", "education_num", "capital_gain",
    "capital_loss", "hours_per_week",
]


class Preprocessor:
    """
    Transforms raw Adult DataFrame into feature matrices X_train / X_test
    and stores dataset + subgroup metadata in the database.
    """

    def __init__(self, test_size: float = 0.2, random_seed: int = 42):
        self.test_size   = test_size
        self.random_seed = random_seed
        self.scaler      = StandardScaler()
        self.feature_names: List[str] = []
        self.dataset_id: Optional[int] = None

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
               pd.DataFrame, pd.DataFrame]:
        """
        Fit the preprocessor on the full dataset and return:
            X_train, X_test, y_train, y_test,
            meta_train (sensitive cols + index),
            meta_test  (sensitive cols + index)
        """
        y = df[TARGET_COL].values.astype(int)

        # Keep sensitive attributes aside for subgroup analysis
        sensitive_df = df[SENSITIVE_ATTRIBUTES + ["native_country"]].copy()

        # Build feature matrix — exclude target, drop cols, and sensitive cols
        feature_df = df.drop(
            columns=DROP_COLS + SENSITIVE_ATTRIBUTES, errors="ignore"
        )

        # One-hot encode categoricals
        feature_df = pd.get_dummies(
            feature_df,
            columns=[c for c in CATEGORICAL_COLS if c in feature_df.columns],
            drop_first=True,
        )
        # Ensure boolean → int
        bool_cols = feature_df.select_dtypes(include="bool").columns
        feature_df[bool_cols] = feature_df[bool_cols].astype(int)

        self.feature_names = list(feature_df.columns)

        # Train / test split (stratified on target)
        idx = np.arange(len(df))
        (X_train, X_test,
         y_train, y_test,
         idx_train, idx_test) = train_test_split(
            feature_df.values, y, idx,
            test_size=self.test_size,
            random_state=self.random_seed,
            stratify=y,
        )

        # Scale continuous features
        cont_idx = [
            i for i, c in enumerate(self.feature_names)
            if c in CONTINUOUS_COLS
        ]
        X_train[:, cont_idx] = self.scaler.fit_transform(X_train[:, cont_idx])
        X_test[:, cont_idx]  = self.scaler.transform(X_test[:, cont_idx])

        meta_train = sensitive_df.iloc[idx_train].reset_index(drop=True)
        meta_test  = sensitive_df.iloc[idx_test].reset_index(drop=True)

        return X_train, X_test, y_train, y_test, meta_train, meta_test

    def save_dataset_metadata(
        self, db: DatabaseConnection, df: pd.DataFrame,
        X_train: np.ndarray, X_test: np.ndarray,
        meta_train: pd.DataFrame, meta_test: pd.DataFrame,
    ) -> int:
        """
        Store dataset record + all subgroup stats in DB.
        Returns the dataset_id.
        """
        # Insert dataset record
        db.execute(
            """
            INSERT OR IGNORE INTO datasets
                (name, description, n_samples, n_features, target_column, source_url)
            VALUES (?,?,?,?,?,?)
            """,
            (
                "adult_income",
                "UCI Adult Income dataset — predict whether income exceeds $50K/yr",
                len(df),
                X_train.shape[1],
                TARGET_COL,
                "https://archive.ics.uci.edu/ml/datasets/adult",
            ),
        )
        db.commit()
        row = db.fetchone("SELECT id FROM datasets WHERE name = 'adult_income'")
        dataset_id = row["id"]
        self.dataset_id = dataset_id

        # Insert subgroup stats for each sensitive attribute × split
        for attr in SENSITIVE_ATTRIBUTES:
            for split_name, meta, y in [
                ("train", meta_train, None),
                ("test",  meta_test,  None),
            ]:
                vals = meta[attr].value_counts()
                # compute positive rates per group from full df (approximate)
                for val, size in vals.items():
                    db.execute(
                        """
                        INSERT OR IGNORE INTO subgroups
                            (dataset_id, attribute, value, split, size, positive_rate)
                        VALUES (?,?,?,?,?,?)
                        """,
                        (dataset_id, attr, str(val), split_name, int(size), None),
                    )
        db.commit()

        print(f"  Dataset '{dataset_id}' saved to DB.")
        return dataset_id


# Allow running directly to verify preprocessing
if __name__ == "__main__":
    from database.connection import DEFAULT_DB_PATH

    if DEFAULT_DB_PATH.exists():
        DEFAULT_DB_PATH.unlink()

    print("[preprocess] Loading Adult dataset...")
    df = load_adult()

    prep = Preprocessor()
    X_train, X_test, y_train, y_test, meta_train, meta_test = prep.fit_transform(df)

    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"  y_train positive rate: {y_train.mean():.3f}")
    print(f"  Features ({len(prep.feature_names)}): {prep.feature_names[:5]}...")

    with DatabaseConnection() as db:
        prep.save_dataset_metadata(db, df, X_train, X_test, meta_train, meta_test)

    print("[preprocess] Done.")
