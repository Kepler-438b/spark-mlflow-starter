"""Reusable Milestone 2 helpers shared by `notebooks/sandbox.ipynb` and `src/02_train_model.py`.

Everything here is plain pandas / scikit-learn / LightGBM, so it can be tested without the
Docker stack (MLflow, MinIO, Redis).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render plots to files; there is no screen inside the container.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import FixedThresholdClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

TARGET = "churned_within_30d"
ENTITY_KEY = "emp_id"
TIMESTAMP_COL = "event_timestamp"
FEATURE_VIEW_NAME = "employee_churn_features"

# Business value of one flagged employee (see docs/STUDENT_ASSIGNMENT.md, Milestone 2).
RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0

CATEGORICAL_FEATURES = ["department", "seniority_level", "work_mode"]
NUMERIC_FEATURES = [
    # Rolling behavioral features from Milestone 1
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
    # Profile attributes
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    # Survey attributes (enps_score is 15% NULL in T2, hence the imputers below)
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
FEAST_FEATURE_REFS = [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURES]


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_entity_spine(entity_input: Path) -> pd.DataFrame:
    """Read the labeled `(emp_id, event_timestamp, churned_within_30d)` rows from T0."""
    spine = pd.read_parquet(entity_input, columns=[ENTITY_KEY, TIMESTAMP_COL, TARGET])
    spine[TIMESTAMP_COL] = pd.to_datetime(spine[TIMESTAMP_COL], utc=True)
    return spine


def fetch_training_frame(
    entity_df: pd.DataFrame, feast_repo: Path, employees_per_batch: int = 100
) -> pd.DataFrame:
    """Point-in-time join of the entity spine with the Feast offline store.

    Feast's file offline store joins every entity row with every feature row of the same
    employee before filtering by time, so memory grows with (rows per employee)^2. Asking for
    ~100 employees at a time keeps the join small (a single call on all of T0 needs many GB).
    """
    from feast import FeatureStore  # Imported lazily so unit tests do not need Feast.

    store = FeatureStore(repo_path=str(feast_repo))
    employees = entity_df[ENTITY_KEY].drop_duplicates().sort_values().to_list()
    parts = []
    for start in range(0, len(employees), employees_per_batch):
        batch_ids = employees[start : start + employees_per_batch]
        batch = entity_df[entity_df[ENTITY_KEY].isin(batch_ids)]
        parts.append(
            store.get_historical_features(entity_df=batch, features=FEAST_FEATURE_REFS).to_df()
        )
    training_df = pd.concat(parts, ignore_index=True)
    if len(training_df) != len(entity_df):
        raise ValueError(
            f"Feast returned {len(training_df):,} rows for {len(entity_df):,} entity rows."
        )
    training_df[TIMESTAMP_COL] = pd.to_datetime(training_df[TIMESTAMP_COL], utc=True)
    return training_df.sort_values([TIMESTAMP_COL, ENTITY_KEY]).reset_index(drop=True)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select model inputs with stable dtypes (strings + float64).

    Every numeric column is cast to float64 so the MLflow signature accepts NaN in any of them
    (an `int` column with a missing value would otherwise fail schema enforcement in M3).
    """
    features = df[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        features[col] = features[col].astype("string").astype(object)
    for col in NUMERIC_FEATURES:
        features[col] = pd.to_numeric(features[col], errors="coerce").astype("float64")
    return features


@dataclass(frozen=True)
class TemporalSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series


def temporal_split(df: pd.DataFrame, cutoff_date: str) -> TemporalSplit:
    """Train on rows before `cutoff_date`, validate on rows on/after it. Never random."""
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    timestamps = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    train_mask = timestamps < cutoff
    train, val = df[train_mask], df[~train_mask]
    if train.empty or val.empty:
        raise ValueError(f"Cutoff {cutoff_date} leaves an empty train or validation set.")
    return TemporalSplit(
        X_train=prepare_features(train),
        y_train=train[TARGET].astype(int),
        X_val=prepare_features(val),
        y_val=val[TARGET].astype(int),
    )


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def build_logistic_regression(**params: object) -> Pipeline:
    """Baseline: scaled linear model with balanced class weights."""
    model_params = {"class_weight": "balanced", "max_iter": 2000, "C": 1.0, **params}
    return Pipeline(
        [
            ("preprocess", _preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(**model_params)),
        ]
    )


def build_lightgbm(scale_pos_weight: float, **params: object) -> Pipeline:
    """Challenger: gradient-boosted trees, re-weighted for the ~1.5% positive class."""
    model_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
        "verbose": -1,
        **params,
    }
    return Pipeline(
        [
            ("preprocess", _preprocessor(scale_numeric=False)),
            ("model", LGBMClassifier(**model_params)),
        ]
    )


def model_params(pipeline: Pipeline) -> dict[str, object]:
    """Hyperparameters of the final estimator, for `mlflow.log_params`."""
    estimator = pipeline.named_steps["model"]
    return {k: v for k, v in estimator.get_params().items() if v is not None}


# --------------------------------------------------------------------------------------
# Metrics & decision threshold
# --------------------------------------------------------------------------------------
def business_profit_eur(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """`TP * 13,000 - FP * 2,000`: value of the retention campaign triggered by the model."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR


def best_profit_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Return the probability threshold (0.01 grid) that maximizes business profit."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    profits = [business_profit_eur(y_true, (proba >= t).astype(int)) for t in grid]
    best = int(np.argmax(profits))
    return float(grid[best]), float(profits[best])


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Validation metrics logged to MLflow."""
    y_true = np.asarray(y_true)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "business_profit_eur": business_profit_eur(y_true, y_pred),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "flagged_share": float(y_pred.mean()),
    }


def with_threshold(fitted_pipeline: Pipeline, threshold: float) -> FixedThresholdClassifier:
    """Bake the profit-optimal threshold into the model.

    `predict()` then returns 0/1 at that threshold and `predict_proba()` stays unchanged, so
    Milestone 3 needs no knowledge of the threshold.
    """
    return FixedThresholdClassifier(
        fitted_pipeline, threshold=threshold, response_method="predict_proba"
    )


# --------------------------------------------------------------------------------------
# Feature importance plot
# --------------------------------------------------------------------------------------
def feature_importance(pipeline: Pipeline) -> pd.Series:
    """Importance per transformed feature: LightGBM gain or |LR coefficient|."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "booster_"):
        values = estimator.booster_.feature_importance(importance_type="gain")
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_[0])
    else:
        raise TypeError(f"Unsupported estimator: {type(estimator).__name__}")
    return pd.Series(values, index=names).sort_values(ascending=False)


def plot_feature_importance(
    importance: pd.Series, title: str, output_path: Path, top_n: int = 20
) -> Path:
    """Save a horizontal bar chart of the top features as PNG."""
    top = importance.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.32 * len(top) + 1)))
    ax.barh(top.index, top.values, color="#3b6ea5")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
