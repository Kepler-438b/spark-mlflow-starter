"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

TODO (Student Deliverable):
1. Initialize a SparkSession via `src.common.spark_session.get_spark_session`.
2. Read the input Parquet dataset (default: `data/raw_T0_train.parquet`).
3. Compute rolling 7-day and 30-day behavioral features per `emp_id` ordered by
   `event_timestamp` using PySpark `Window` functions (no future leakage!):
   - `avg_daily_hours_7d`, `avg_daily_hours_30d`
   - `overtime_days_7d` (days with `daily_hours > 9.0`)
   - `weekend_work_days_30d`
   - `avg_billable_ratio_30d`
   - `created_timestamp` (`current_timestamp()`)
4. Write the resulting feature table as Parquet to MinIO (`s3a://feast-offline/...`
   or via pyarrow/s3fs to `s3://feast-offline/...`) ensuring UTC timestamps.
5. Unless `--skip-materialize` is set:
   - Run `FeatureStore(repo_path=feast_repo).apply(...)` (or `feast apply`).
   - Materialize features into Redis online store (`store.materialize(...)`).
   - Verify a sample `store.get_historical_features(...)` call succeeds without leakage.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from feature_repo.features import OFFLINE_FEATURES_URI, employee, employee_churn_features
from src.common.spark_session import get_spark_session

# A day counts as overtime when an employee works more than this many hours.
OVERTIME_THRESHOLD_HOURS = 9.0


def compute_rolling_features(df: DataFrame) -> DataFrame:
    # the arrow -> means "returns", it says what the output of the function is going to be.
    """Add leak-free rolling 7-day and 30-day behavioral features per employee.

    The input has one row per employee per calendar day, so N rows equal N days. Each window
    ends at the current row (0), so a row never sees later dates. An employee's first rows
    use however many days are available so far.
    """
    # Keep each employee separate and sort their days from oldest to newest.
    per_employee = Window.partitionBy("emp_id").orderBy("event_timestamp")
    # From 6 rows back up to the current row = 7 days. The 0 means "stop at today".
    last_7_days = per_employee.rowsBetween(-6, 0)
    # The same idea with 29 rows back = 30 days.
    last_30_days = per_employee.rowsBetween(-29, 0)

    # 1 on overtime days, otherwise 0, so that adding them up counts the overtime days.
    is_overtime = F.when(F.col("daily_hours") > OVERTIME_THRESHOLD_HOURS, 1).otherwise(0)

    # Each withColumn adds one column, and .over(...) chooses the window it is calculated on.
    # All original columns (department, tenure, survey scores, ...) are kept unchanged.
    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(last_7_days))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(last_30_days))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(last_7_days))
        .withColumn("weekend_work_days_30d", F.sum("is_weekend_work").over(last_30_days))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(last_30_days))
        .withColumn("created_timestamp", F.current_timestamp())
    )


def write_offline_features(features: DataFrame, output_uri: str) -> None:
    """Overwrite the offline feature table as Parquet in MinIO. We changed the original data using Spark, and now we want to save the results using MinIO.

    Spark's S3 connector uses the `s3a://` scheme, while Feast and pyarrow use `s3://`. Both
    refer to the same object path.
    """
    # Change only the prefix. The bucket and path stay the same.
    spark_uri = output_uri.replace("s3://", "s3a://", 1)
    # "overwrite" replaces the table from the previous run instead of adding to it.
    features.write.mode("overwrite").parquet(spark_uri)


def materialize_features(feast_repo: Path, start: datetime, end: datetime) -> FeatureStore:
    """Register the Feast definitions and load each employee's latest features into Redis."""
    # Connect to Feast using the settings in feature_repo/feature_store.yaml.
    store = FeatureStore(repo_path=str(feast_repo))
    # Register the definitions from feature_repo/features.py.
    # reads feature_store.yaml, which says where Redis is (redis:6379)
    store.apply([employee, employee_churn_features])
    # Copy the newest values per employee in this date range from MinIO to Redis.
    store.materialize(start_date=start, end_date=end)
    return store


def verify_historical_features(store: FeatureStore, expected: pd.DataFrame) -> None:
    """Check that Feast returns the values known at the requested time, not later ones.

    `expected` holds one day of features for a few employees. Querying at noon that day must
    return exactly that day's row, even though the table also contains later dates.
    """
    # Feast reads past values from MinIO using get_historical_features()

    # Check every feature listed in the FeatureView.
    columns = [field.name for field in employee_churn_features.features]
    expected = expected.sort_values("emp_id").reset_index(drop=True)
    # Build the question for Feast: which employees, and as of what time? (noon that day)
    entities = expected[["emp_id", "event_timestamp"]].copy()
    entities["event_timestamp"] = pd.to_datetime(entities["event_timestamp"], utc=True) + timedelta(
        hours=12
    )
    # Ask Feast for the values that were known at that time.
    actual = store.get_historical_features(
        entity_df=entities,
        features=[f"{employee_churn_features.name}:{name}" for name in columns],
    ).to_df()
    # Use the same row order as `expected`, then fail with an error if any value differs.
    actual = actual.sort_values("emp_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[columns], expected[columns], check_dtype=False)


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    # Start Spark with the shared project settings (UTC, MinIO access).
    spark = get_spark_session(
        "build-features",
        # Spark's default (INT96) loses the UTC marker when Feast/pyarrow read the file.
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        # Read the daily table and add the rolling features.
        raw = spark.read.parquet(str(input_path))
        features = compute_rolling_features(raw)
        # Print the first 10 rows as a quick visual check.
        features.select(
            "emp_id",
            "event_timestamp",
            "daily_hours",
            "avg_daily_hours_7d",
            "avg_daily_hours_30d",
            "overtime_days_7d",
            "weekend_work_days_30d",
            "avg_billable_ratio_30d",
        ).orderBy("emp_id", "event_timestamp").show(10)

        # Save the full table to MinIO (the offline store).
        write_offline_features(features, output_uri)
        print(f"Wrote offline features to {output_uri}")

        # With --skip-materialize, stop here and leave Feast and Redis untouched.
        if skip_materialize:
            return

        # Find the first and last date in the data, so that all of it is materialized.
        # Epoch seconds avoid the driver's local timezone when converting to Python datetimes.
        bounds = raw.select(
            F.min(F.unix_timestamp("event_timestamp")).alias("start"),
            F.max(F.unix_timestamp("event_timestamp")).alias("end"),
        ).first()
        start = datetime.fromtimestamp(bounds["start"], tz=UTC)
        end = datetime.fromtimestamp(bounds["end"], tz=UTC)

        # Take 5 employees from a day in the middle of the data. Later days exist after it, so
        # the check below would notice if Feast returned future values.
        midpoint = (start + (end - start) / 2).date()
        sample = (
            features.filter(F.to_date("event_timestamp") == F.lit(midpoint))
            .orderBy("emp_id")
            .limit(5)
            .toPandas()
        )

        # Load the latest features into Redis (the online store), then run the check.
        store = materialize_features(feast_repo, start, end)
        print(f"Materialized features into Redis for {start:%Y-%m-%d} to {end:%Y-%m-%d}")

        verify_historical_features(store, sample)
        print(f"Verified point-in-time features for {len(sample)} employees on {midpoint}")
    # Always shut Spark down, even if something above failed.
    finally:
        spark.stop()


# Defines the options you can pass on the command line, such as --skip-materialize.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


# Runs only when this file is executed directly, not when another file imports it.
if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
