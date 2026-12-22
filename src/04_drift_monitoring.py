"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

Compares one scored batch (`--current`) with the training-period data (`--reference`):

1. Feature drift: PSI of each raw input column against all of T0.
2. Prediction drift: PSI of `prediction_proba` against T0 days the model was NOT trained on.
   Scores on training days are over-confident and would make every new batch look drifted.
3. Missing values, mainly the share of NULL `enps_score`.

The results go to an HTML report, Prometheus Pushgateway and Postgres (`drift_runs`).
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import psycopg2
from evidently import Report
from evidently.metrics import MissingValueCount, ValueDrift
from evidently.presets import DataDriftPreset
from mlflow.models import get_model_info
from mlflow.tracking import MlflowClient
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)
from src.common.spark_session import get_spark_session

PREDICTION = "prediction_proba"
# Raw input columns present in both T0 and the scored batches.
MONITORED_FEATURES = [
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
# `tenure_years` and `months_since_promotion` grow with the calendar, so 2 of 16 columns
# (12.5%) drift even in a healthy batch. One more drifted column (18.8%) crosses this limit.
DRIFT_SHARE_THRESHOLD = 0.15
PREDICTION_PSI_THRESHOLD = 0.2


def score_reference(reference_path: Path, model_name: str, model_version: str) -> pd.DataFrame:
    """Score the reference with the model version that scored the batch.

    Days before the model's training cutoff get NaN, which Evidently ignores.
    """
    # Reuse the Milestone 3 steps, so reference and batch are scored in the same way.
    inference = importlib.import_module("src.03_batch_inference")
    model_uri = f"models:/{model_name}/{model_version}"
    spark = get_spark_session("drift-reference")
    try:
        reference = inference.build_batch_features(spark, reference_path)
    finally:
        spark.stop()

    model_input = inference.align_to_signature(
        reference, get_model_info(model_uri).signature.inputs
    )
    reference[PREDICTION] = mlflow.sklearn.load_model(model_uri).predict_proba(model_input)[:, 1]

    client = MlflowClient()
    training_run = client.get_run(client.get_model_version(model_name, model_version).run_id)
    cutoff = pd.Timestamp(training_run.data.params["cutoff_date"], tz="UTC")
    reference.loc[reference["event_timestamp"] < cutoff, PREDICTION] = np.nan
    return reference


def compute_drift(
    reference: pd.DataFrame, current: pd.DataFrame, html_report_path: Path | None = None
) -> dict:
    """Run Evidently and return the metrics published to Prometheus and Postgres."""
    columns = [*MONITORED_FEATURES, PREDICTION]
    report = Report(
        [
            DataDriftPreset(columns=MONITORED_FEATURES, method="psi"),
            ValueDrift(column=PREDICTION, method="psi"),
            MissingValueCount(column="enps_score"),
        ],
        include_tests=True,
    )
    snapshot = report.run(reference_data=reference[columns], current_data=current[columns])
    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))

    psi: dict[str, float] = {}
    drift_share = None
    for metric in snapshot.dict()["metrics"]:
        kind = metric["config"]["type"].rsplit(":", 1)[-1]
        if kind == "DriftedColumnsCount":
            drift_share = float(metric["value"]["share"])
        elif kind == "ValueDrift":
            psi[metric["config"]["column"]] = float(metric["value"])
    if drift_share is None or set(psi) != set(columns):
        raise ValueError("Evidently did not return drift results for every monitored column.")

    prediction_psi = psi.pop(PREDICTION)
    return {
        "feature_psi": psi,
        "drifted_features_share": drift_share,
        "prediction_drift_score": prediction_psi,
        "dataset_drift_detected": (
            drift_share >= DRIFT_SHARE_THRESHOLD or prediction_psi >= PREDICTION_PSI_THRESHOLD
        ),
        "missing_ratio": current[MONITORED_FEATURES].isna().mean().astype(float).to_dict(),
        "daily_hours_mean": float(current["daily_hours"].mean()),
        "mean_predicted_prob": float(current[PREDICTION].mean()),
    }


def push_metrics(result: dict, batch_name: str, pushgateway_url: str) -> None:
    """Publish the gauges that the Grafana dashboard and alert rules read."""
    registry = CollectorRegistry()

    def gauge(name: str, description: str, value: float) -> None:
        Gauge(name, description, registry=registry).set(value)

    def gauge_per_feature(name: str, description: str, values: dict[str, float]) -> None:
        metric = Gauge(name, description, ["feature"], registry=registry)
        for feature, value in values.items():
            metric.labels(feature=feature).set(value)

    gauge(
        METRIC_DATASET_DRIFT_DETECTED,
        "1 when dataset or prediction drift exceeds its threshold.",
        float(result["dataset_drift_detected"]),
    )
    gauge(
        METRIC_DATASET_DRIFT_SHARE,
        "Share of monitored columns with drift.",
        result["drifted_features_share"],
    )
    gauge(
        METRIC_PREDICTION_DRIFT_SCORE,
        "PSI of prediction_proba.",
        result["prediction_drift_score"],
    )
    gauge(
        METRIC_MEAN_PREDICTED_PROB,
        "Mean predicted churn probability.",
        result["mean_predicted_prob"],
    )
    gauge_per_feature(METRIC_DATA_DRIFT_PSI, "PSI per feature.", result["feature_psi"])
    gauge_per_feature(
        METRIC_MISSING_VALUE_RATIO, "Missing-value share per feature.", result["missing_ratio"]
    )
    # The `batch` label comes from the grouping key; a re-run replaces that batch's values.
    push_to_gateway(
        pushgateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        grouping_key={"batch": batch_name},
        registry=registry,
    )


def save_run(
    result: dict,
    batch_name: str,
    model_name: str,
    model_version: str,
    report_path: Path | None,
    dsn: str,
) -> None:
    """Append one summary row to `drift_runs` (the Grafana run history table)."""
    row = {
        "batch_name": batch_name,
        "model_name": model_name,
        "model_version": model_version,
        "dataset_drift_detected": result["dataset_drift_detected"],
        "drifted_features_share": result["drifted_features_share"],
        "max_feature_psi": max(result["feature_psi"].values()),
        "prediction_drift_score": result["prediction_drift_score"],
        "enps_missing_ratio": result["missing_ratio"]["enps_score"],
        "daily_hours_mean": result["daily_hours_mean"],
        "mean_predicted_prob": result["mean_predicted_prob"],
        "report_path": report_path.as_posix() if report_path else None,
    }
    connection = psycopg2.connect(dsn)
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO drift_runs (
                    batch_name, model_name, model_version, dataset_drift_detected,
                    drifted_features_share, max_feature_psi, prediction_drift_score,
                    enps_missing_ratio, daily_hours_mean, mean_predicted_prob, report_path
                ) VALUES (
                    %(batch_name)s, %(model_name)s, %(model_version)s, %(dataset_drift_detected)s,
                    %(drifted_features_share)s, %(max_feature_psi)s, %(prediction_drift_score)s,
                    %(enps_missing_ratio)s, %(daily_hours_mean)s, %(mean_predicted_prob)s,
                    %(report_path)s
                )
                """,
                row,
            )
    finally:
        connection.close()


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> None:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    current = pd.read_parquet(current_path)
    # Milestone 3 records which model version produced the predictions.
    model_version = str(current["model_version"].iloc[0])
    reference = score_reference(reference_path, settings.mlflow_model_name, model_version)

    result = compute_drift(reference, current, html_report_path)
    push_metrics(result, batch_name, settings.pushgateway_url)
    save_run(
        result,
        batch_name,
        settings.mlflow_model_name,
        model_version,
        html_report_path,
        settings.monitoring_postgres_dsn,
    )

    status = "DRIFT" if result["dataset_drift_detected"] else "STABLE"
    top = sorted(result["feature_psi"].items(), key=lambda item: item[1], reverse=True)[:3]
    print(
        f"[{batch_name}] {status}: drifted share {result['drifted_features_share']:.3f}, "
        f"prediction PSI {result['prediction_drift_score']:.3f}, "
        f"eNPS missing {result['missing_ratio']['enps_score']:.1%}, "
        f"top PSI {', '.join(f'{name}={value:.3f}' for name, value in top)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
    )
