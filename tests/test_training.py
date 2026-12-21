"""Unit tests for the Milestone 2 training helpers (no MLflow / Feast / Docker needed)."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from src.common.training import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    best_profit_threshold,
    build_lightgbm,
    build_logistic_regression,
    business_profit_eur,
    evaluate,
    feature_importance,
    temporal_split,
    with_threshold,
)


def _frame(n_days: int = 60, n_employees: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-04-01", periods=n_days, freq="D", tz="UTC")
    rows = []
    for emp in range(n_employees):
        for day in days:
            rows.append({"emp_id": f"EMP_{emp:04d}", "event_timestamp": day})
    df = pd.DataFrame(rows)
    for col in NUMERIC_FEATURES:
        df[col] = rng.normal(size=len(df))
    df["department"] = rng.choice(["Data", "Sales"], size=len(df))
    df["seniority_level"] = rng.choice(["Junior", "Senior"], size=len(df))
    df["work_mode"] = rng.choice(["Remote", "Onsite"], size=len(df))
    df[TARGET] = (df["enps_score"] + rng.normal(scale=0.5, size=len(df)) < -1.2).astype(int)
    return df


def test_business_profit_formula() -> None:
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 0, 1, 0, 1])  # TP=2, FP=1
    assert business_profit_eur(y_true, y_pred) == 2 * 13_000 - 1 * 2_000


def test_best_profit_threshold_beats_extremes() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    threshold, profit = best_profit_threshold(y_true, proba)
    assert 0.3 < threshold <= 0.6
    assert profit == 2 * 13_000


def test_temporal_split_has_no_overlap() -> None:
    df = _frame()
    split = temporal_split(df, "2026-05-15")
    train_ts = df.loc[split.X_train.index, "event_timestamp"]
    val_ts = df.loc[split.X_val.index, "event_timestamp"]
    assert train_ts.max() < pd.Timestamp("2026-05-15", tz="UTC") <= val_ts.min()
    assert list(split.X_train.columns) == FEATURES
    assert all(split.X_train[c].dtype == "float64" for c in NUMERIC_FEATURES)


def test_temporal_split_rejects_empty_side() -> None:
    with pytest.raises(ValueError):
        temporal_split(_frame(), "2030-01-01")


@pytest.mark.parametrize("family", ["logistic_regression", "lightgbm"])
def test_pipelines_survive_missing_values(family: str) -> None:
    split = temporal_split(_frame(), "2026-05-15")
    pipeline = (
        build_logistic_regression()
        if family == "logistic_regression"
        else build_lightgbm(scale_pos_weight=5.0, n_estimators=20)
    )
    pipeline.fit(split.X_train, split.y_train)

    # Simulate T2: 15% NULL enps_score plus an unseen category.
    X = split.X_val.copy()
    X.loc[X.sample(frac=0.15, random_state=1).index, "enps_score"] = np.nan
    X.loc[X.index[:3], CATEGORICAL_FEATURES[0]] = "BrandNewDepartment"

    model = with_threshold(pipeline, 0.3)
    proba = model.predict_proba(X)[:, 1]
    assert not np.isnan(proba).any()
    assert set(np.unique(model.predict(X))) <= {0, 1}
    np.testing.assert_array_equal(model.predict(X), (proba >= 0.3).astype(int))

    metrics = evaluate(split.y_val.to_numpy(), pipeline.predict_proba(split.X_val)[:, 1], 0.3)
    assert {"roc_auc", "f1", "business_profit_eur"} <= metrics.keys()
    assert len(feature_importance(pipeline)) > len(NUMERIC_FEATURES)


def test_champion_gate_prefers_higher_profit() -> None:
    train_module = importlib.import_module("src.02_train_model")
    challenger = {"business_profit_eur": 100.0, "roc_auc": 0.7}
    assert train_module.is_better(challenger, None)
    assert train_module.is_better(challenger, {"business_profit_eur": 50.0, "roc_auc": 0.9})
    assert not train_module.is_better(challenger, {"business_profit_eur": 100.0, "roc_auc": 0.7})
    assert not train_module.is_better(challenger, {"business_profit_eur": 150.0, "roc_auc": 0.5})
