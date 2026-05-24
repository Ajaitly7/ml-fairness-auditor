"""
database/models.py
------------------
Dataclasses mirroring every table in schema.sql.
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Dataset:
    name: str
    target_column: str
    description: Optional[str] = None
    n_samples: Optional[int] = None
    n_features: Optional[int] = None
    source_url: Optional[str] = None
    id: Optional[int] = None
    loaded_at: Optional[datetime] = None


@dataclass
class Subgroup:
    dataset_id: int
    attribute: str       # e.g. 'sex', 'race', 'age_group'
    value: str           # e.g. 'Female', 'Black', '18-35'
    split: str           # 'train' | 'test'
    size: int
    positive_rate: Optional[float] = None
    id: Optional[int] = None
    created_at: Optional[datetime] = None

    SPLITS = ("train", "test")

    def validate(self) -> None:
        if self.split not in self.SPLITS:
            raise ValueError(f"split must be one of {self.SPLITS}")
        if self.positive_rate is not None and not (0.0 <= self.positive_rate <= 1.0):
            raise ValueError("positive_rate must be between 0.0 and 1.0")


@dataclass
class Experiment:
    dataset_id: int
    model_name: str      # 'logistic_regression' | 'random_forest' | 'xgboost'
    hyperparams: Optional[str] = None   # JSON string
    random_seed: int = 42
    id: Optional[int] = None
    run_at: Optional[datetime] = None

    MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")

    def validate(self) -> None:
        if self.model_name not in self.MODEL_NAMES:
            raise ValueError(f"model_name must be one of {self.MODEL_NAMES}")


@dataclass
class ModelMetrics:
    experiment_id: int
    split: str
    accuracy: Optional[float] = None
    precision_score: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None
    id: Optional[int] = None
    created_at: Optional[datetime] = None

    def validate(self) -> None:
        for name in ("accuracy", "precision_score", "recall", "f1", "roc_auc"):
            val = getattr(self, name)
            if val is not None and not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {val}")


@dataclass
class SubgroupPrediction:
    experiment_id: int
    subgroup_id: int
    n_samples: Optional[int] = None
    n_positive_pred: Optional[int] = None
    n_true_positive: Optional[int] = None
    n_false_positive: Optional[int] = None
    n_true_negative: Optional[int] = None
    n_false_negative: Optional[int] = None
    predicted_pos_rate: Optional[float] = None
    tpr: Optional[float] = None
    fpr: Optional[float] = None
    id: Optional[int] = None
    created_at: Optional[datetime] = None


@dataclass
class FairnessMetric:
    experiment_id: int
    attribute: str
    metric_name: str
    value: Optional[float] = None
    reference_group: Optional[str] = None
    comparison_group: Optional[str] = None
    passes_threshold: Optional[bool] = None
    threshold_used: Optional[float] = None
    id: Optional[int] = None
    created_at: Optional[datetime] = None

    METRIC_NAMES = (
        "demographic_parity_diff",
        "disparate_impact_ratio",
        "equalized_odds_diff",
        "equal_opportunity_diff",
        "calibration_error_diff",
    )

    def validate(self) -> None:
        if self.metric_name not in self.METRIC_NAMES:
            raise ValueError(
                f"metric_name must be one of {self.METRIC_NAMES}"
            )


@dataclass
class SignificanceTest:
    experiment_id: int
    attribute: str
    test_name: str
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    is_significant: Optional[bool] = None
    alpha: float = 0.05
    id: Optional[int] = None
    created_at: Optional[datetime] = None
