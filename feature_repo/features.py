"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

TODO (Student Deliverable):
1. Define the `emp_id` `Entity` (`join_keys=["emp_id"]`).
2. Define a `FileSource` pointing to `OFFLINE_FEATURES_URI` in MinIO:
   - `timestamp_field="event_timestamp"`
   - `created_timestamp_column="created_timestamp"`
   - `s3_endpoint_override=S3_ENDPOINT_URL`
3. Define a `FeatureView` (`name="employee_churn_features"`, `online=True`) exposing:
   - Rolling 7d and 30d behavioral features (`avg_daily_hours_7d`, `avg_daily_hours_30d`,
     `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d`)
   - Profile & survey attributes (`department`, `seniority_level`, `work_mode`,
     `compa_ratio`, `tenure_years`, `months_since_promotion`, `distance_km`,
     `daily_hours`, `enps_score`, `work_life_balance`, `compensation_fairness`,
     `manager_support`, `career_growth`)
4. Apply your definitions with `feast -c feature_repo apply` after building features.
"""

# This file tells Feast which features exist and where they are!

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

employee = Entity(
    name="emp_id",
    join_keys=["emp_id"],
    value_type=ValueType.STRING,
    description="CorpTech employee identifier.",
)

employee_churn_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    s3_endpoint_override=S3_ENDPOINT_URL,
)

# The offline table also holds the target, `churned_within_30d`. It is deliberately left out of
# this schema so that it can never be served as a model feature.
employee_churn_features = FeatureView(
    name="employee_churn_features",
    entities=[employee],
    ttl=DEFAULT_FEATURE_TTL,
    online=True,
    source=employee_churn_source,
    schema=[
        # Rolling behavioral features
        Field(name="avg_daily_hours_7d", dtype=Float64),
        Field(name="avg_daily_hours_30d", dtype=Float64),
        Field(name="overtime_days_7d", dtype=Int64),
        Field(name="weekend_work_days_30d", dtype=Int64),
        Field(name="avg_billable_ratio_30d", dtype=Float64),
        # Profile attributes
        Field(name="department", dtype=String),
        Field(name="seniority_level", dtype=String),
        Field(name="work_mode", dtype=String),
        Field(name="compa_ratio", dtype=Float64),
        Field(name="tenure_years", dtype=Float64),
        Field(name="months_since_promotion", dtype=Float64),
        Field(name="distance_km", dtype=Float64),
        Field(name="daily_hours", dtype=Float64),
        # Survey attributes
        Field(name="enps_score", dtype=Float64),
        Field(name="work_life_balance", dtype=Float64),
        Field(name="compensation_fairness", dtype=Float64),
        Field(name="manager_support", dtype=Float64),
        Field(name="career_growth", dtype=Float64),
    ],
)
