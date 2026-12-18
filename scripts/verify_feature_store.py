"""Demonstrate point-in-time-correct offline reads and low-latency online reads from Feast.

Run after `make build-features`:
    docker compose exec -T spark-jupyter python scripts/verify_feature_store.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore

RAW_PATH = Path("data/raw_T0_train.parquet")
VIEW = "employee_churn_features"
ROLLING = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]
REFS = [f"{VIEW}:{name}" for name in ROLLING]
ONLINE_REQUESTS = 500


def expected_as_of(raw: pd.DataFrame, emp_id: str, as_of: pd.Timestamp) -> dict[str, float]:
    """Recompute the features from raw data, using only rows dated at or before `as_of`."""
    known = raw[(raw["emp_id"] == emp_id) & (raw["event_timestamp"] <= as_of)]
    if known.empty:
        return dict.fromkeys(ROLLING, np.nan)
    last_7, last_30 = known.tail(7), known.tail(30)
    return {
        "avg_daily_hours_7d": last_7["daily_hours"].mean(),
        "avg_daily_hours_30d": last_30["daily_hours"].mean(),
        "overtime_days_7d": (last_7["daily_hours"] > 9.0).sum(),
        "weekend_work_days_30d": last_30["is_weekend_work"].sum(),
        "avg_billable_ratio_30d": last_30["billable_ratio"].mean(),
    }


def assert_matches(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    np.testing.assert_allclose(
        actual[ROLLING].astype(float), expected[ROLLING].astype(float), rtol=1e-9, atol=1e-9
    )


def verify_offline(store: FeatureStore, raw: pd.DataFrame) -> None:
    emp_id = raw["emp_id"].min()
    others = raw["emp_id"].drop_duplicates().sample(20, random_state=42)
    times = pd.to_datetime(
        [
            "2025-12-31 12:00:00",  # before any data: must be empty
            "2026-01-08 12:00:00",
            "2026-03-31 23:59:59",  # one second before the next day's row exists
            "2026-04-01 00:00:00",  # exactly when that row appears
            "2026-06-30 12:00:00",
        ],
        utc=True,
    )
    pairs = [(emp, ts) for emp in dict.fromkeys([emp_id, *others]) for ts in times]
    entities = pd.DataFrame(pairs, columns=["emp_id", "event_timestamp"])

    actual = store.get_historical_features(entity_df=entities, features=REFS).to_df()
    actual = actual.sort_values(["emp_id", "event_timestamp"]).reset_index(drop=True)
    expected = pd.DataFrame(
        [expected_as_of(raw, r.emp_id, r.event_timestamp) for r in actual.itertuples()]
    )

    print(f"\n1. get_historical_features: {emp_id} as of different times")
    print(actual.loc[actual["emp_id"] == emp_id, ["event_timestamp", *ROLLING]].to_string())
    if len(actual) != len(entities):
        raise AssertionError(f"Expected {len(entities)} rows, got {len(actual)}")
    assert_matches(actual, expected)
    print(f"PASS: {len(actual)} rows equal a recomputation that only sees data up to each time")


def verify_online(store: FeatureStore, raw: pd.DataFrame) -> None:
    emp_ids = sorted(raw["emp_id"].unique())
    actual = store.get_online_features(
        features=REFS, entity_rows=[{"emp_id": emp} for emp in emp_ids]
    ).to_df()
    latest = raw["event_timestamp"].max()
    history = dict(tuple(raw.groupby("emp_id")))
    expected = pd.DataFrame([expected_as_of(history[emp], emp, latest) for emp in actual["emp_id"]])

    print(f"\n2. get_online_features ({store.config.online_store.type} online store)")
    print(actual.head(3)[["emp_id", *ROLLING]].to_string())
    assert_matches(actual, expected)
    print(f"PASS: latest values are correct for all {len(actual)} employees")

    # The bulk read above has already opened the connection, so this measures warm requests.
    timings_ms = []
    for emp in np.random.default_rng(42).choice(emp_ids, ONLINE_REQUESTS):
        began = time.perf_counter()
        store.get_online_features(features=REFS, entity_rows=[{"emp_id": str(emp)}]).to_dict()
        timings_ms.append((time.perf_counter() - began) * 1000)
    p50, p95, p99 = np.percentile(timings_ms, [50, 95, 99])
    print(
        f"Latency over {ONLINE_REQUESTS} single-employee requests: "
        f"p50={p50:.2f} ms, p95={p95:.2f} ms, p99={p99:.2f} ms"
    )


def main() -> None:
    raw = pd.read_parquet(RAW_PATH).sort_values(["emp_id", "event_timestamp"])
    store = FeatureStore(repo_path="feature_repo")
    verify_offline(store, raw)
    verify_online(store, raw)


if __name__ == "__main__":
    main()
