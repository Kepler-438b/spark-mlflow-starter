"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

The script knows nothing about training. The model comes from the MLflow Registry, and the
columns it needs (names and types) come from the signature stored with that model.

Output: every input column and rolling feature (for Milestone 4 drift monitoring) plus
`prediction` (0/1), `prediction_proba`, `batch_name`, `model_uri` and `model_version`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import get_model_info
from mlflow.tracking import MlflowClient
from mlflow.types import DataType, Schema
from pyspark.sql import SparkSession

from src.common.config import Settings
from src.common.features import compute_rolling_features
from src.common.spark_session import get_spark_session


def build_batch_features(spark: SparkSession, input_path: Path) -> pd.DataFrame:
    """Compute the Milestone 1 rolling features on the incoming batch."""
    features = compute_rolling_features(spark.read.parquet(str(input_path)))
    result = features.drop("created_timestamp").orderBy("event_timestamp", "emp_id").toPandas()
    # Spark returns UTC times without a timezone label, so put the label back.
    result["event_timestamp"] = result["event_timestamp"].dt.tz_localize("UTC")
    return result


def align_to_signature(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Select the model's input columns, in its order and with its types."""
    missing = [name for name in schema.input_names() if name not in df.columns]
    if missing:
        raise ValueError(f"Batch is missing model input columns: {missing}")
    aligned = df[schema.input_names()].copy()
    for column in schema.inputs:
        if column.type == DataType.double:
            aligned[column.name] = aligned[column.name].astype("float64")
    return aligned


def resolve_model_version(model_uri: str) -> str | None:
    """Version behind `models:/name@alias` or `models:/name/version`, for the audit trail."""
    reference = model_uri.removeprefix("models:/")
    if "@" in reference:
        name, alias = reference.split("@", 1)
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    return reference.split("/", 1)[1] if "/" in reference else None


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    model_version = resolve_model_version(model_uri)
    signature = get_model_info(model_uri).signature
    if signature is None:
        raise ValueError(f"{model_uri} has no signature, so its input columns are unknown.")
    # The sklearn flavor is used because pyfunc's predict() returns only the 0/1 label.
    model = mlflow.sklearn.load_model(model_uri)

    spark = get_spark_session("batch-inference")
    try:
        scored = build_batch_features(spark, input_path)
    finally:
        spark.stop()

    model_input = align_to_signature(scored, signature.inputs)
    scored["prediction"] = model.predict(model_input).astype("int32")
    scored["prediction_proba"] = model.predict_proba(model_input)[:, 1].astype("float64")
    scored["batch_name"] = batch_name
    scored["model_uri"] = model_uri
    scored["model_version"] = model_version

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)
    print(
        f"[{batch_name}] scored {len(scored):,} rows with {model_uri} (v{model_version}): "
        f"{int(scored['prediction'].sum()):,} flagged, "
        f"mean probability {scored['prediction_proba'].mean():.4f} -> {output_path}"
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
