# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet` (211,051 rows)
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** computed in `src/common/features.py`, which Milestones 1 and 3 share

| Feature | Window | Calculation |
| :--- | :---: | :--- |
| `avg_daily_hours_7d` | 7 days | Mean of `daily_hours` |
| `avg_daily_hours_30d` | 30 days | Mean of `daily_hours` |
| `overtime_days_7d` | 7 days | Days with `daily_hours > 9.0` |
| `weekend_work_days_30d` | 30 days | Sum of `is_weekend_work` |
| `avg_billable_ratio_30d` | 30 days | Mean of `billable_ratio` |

### Why the windows do not leak the future

Rows are partitioned by `emp_id` and ordered by `event_timestamp`. The windows are `rowsBetween(-6, 0)` and `rowsBetween(-29, 0)`: they end at the current row (`0`), so a row only sees that day and earlier days.

`rowsBetween` counts rows, not days. That is correct here because each employee has exactly one row per calendar day: we checked all three splits and found no gaps or duplicates. If days could be missing, `rangeBetween` on the date would be needed. On an employee's first days the windows are shorter, because no earlier data exists.

### Feast configuration (`feature_repo/features.py`)

- **Entity:** `emp_id` (string join key).
- **`timestamp_field="event_timestamp"`:** the day the values describe, used for the point-in-time join.
- **`created_timestamp_column="created_timestamp"`:** when the row was computed. If the same day exists twice, Feast uses the newest one.
- **FeatureView:** `employee_churn_features` has 18 features and a TTL of 365 days. The target, `churned_within_30d`, is deliberately left out so it can never be served as a feature.

### Point-in-time join

For each `(emp_id, event_timestamp)` in the `T0` label table, `store.get_historical_features()` returns the latest feature row at or before that time and never a later one. Training fetches employees in batches of 100 because Feast's file offline store needs a lot of memory for the full join.

### Verification

- `01_build_features.py` requests features for 5 employees at noon on 2026-04-01 and checks that they equal that day's rows, although later days exist in the table.
- The join returns all 211,051 rows of `T0`.
- `store.get_online_features()` for `EMP_0001` returned the same values from Redis as the employee's latest offline row (2026-06-30).

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | **0.858** | 0.254 | 1,850,000 | No |
| LightGBM (Challenger) | `2026-05-15` | 0.776 | **0.384** | **3,286,000** | **Yes (version 1)** |

- **Split:** training uses days before 2026-05-15 (158,434 rows, 2,246 positives) and validation uses days from then on (52,617 rows, 1,016 positives). The split is never random.
- **Class imbalance:** only about 1.5% of rows are positive, so Logistic Regression uses `class_weight="balanced"` and LightGBM uses `scale_pos_weight`.
- **Decision threshold:** chosen per model to maximize business profit (0.92 for Logistic Regression, 0.36 for LightGBM) and stored inside the model, so inference does not need to know it.
- **Why LightGBM wins with a lower ROC-AUC:** Logistic Regression ranks all employees better, but LightGBM is more precise among those it flags: 274 true and 138 false alarms, against 236 and 609. False alarms cost EUR 2,000 each.
- **Most important LightGBM features (share of gain):** `compa_ratio` (25%), `months_since_promotion` (22%) and `distance_km` (12%).

- **Promotion Gate Logic:** the better of the two candidates (the challenger) is compared with the current `@champion`, which is scored again on the same validation data.
  - The challenger must have a higher `business_profit_eur`. ROC-AUC only breaks an exact tie.
  - If it wins, it is registered and `@champion` moves to the new version. Otherwise the champion stays and the run is tagged `promoted=false`.
  - If no champion exists yet, `MlflowClient` raises an `MlflowException`. The script catches it and promotes the challenger, which is how version 1 was created.

### Limits of these results

- **Profit counts days, not people.** An employee flagged on several days is counted each time. LightGBM flagged 29 different employees and correctly caught 21 of the 50 who left. Counted once per person, the profit is about EUR 257,000.
- **The estimate is optimistic.** The threshold was tuned on the same validation data that is reported here. Labels also look 30 days ahead, so some training rows just before the cutoff reflect departures after it. A 30-day gap before validation and a separate test period would give a stricter estimate.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | No (**STABLE**) | `0.125` (2 of 16) | `0.082` | `0.0%` | `5.28` | `0.68%` |
| `T2_drift` | Yes (**DRIFT ALERT**) | `0.188` (3 of 16) | `0.098` | `15.0%` | `7.40` | `0.49%` |

### How drift is measured

- **Features:** PSI of the 16 raw input columns against all of `T0`. A column counts as drifted at PSI >= 0.1 (Evidently's default for PSI).
- **Predictions:** PSI of `prediction_proba` against `T0` scored by the same model version, using only days on or after the training cutoff (`2026-05-15`). Compared with all of `T0`, which is mostly training data, even the healthy `T1` reached a PSI of 0.27 and would have raised a false alarm.
- **Alert rule:** `mlops_dataset_drift_detected = 1` when the drifted share is >= 0.15 or prediction PSI is >= 0.2. The starter suggested a share of 0.3, but `T2` only reaches 0.188, so that limit would have missed it. The 0.15 limit was chosen after looking at these two batches and should be reviewed as more batches arrive.
- **eNPS alert:** a separate Grafana rule fires when more than 5% of `enps_score` is missing.

### Diagnosis: `T1_normal`

Two columns drift: `months_since_promotion` (PSI 0.705) and `tenure_years` (0.233). Both grow with the calendar, so this is expected and not a fault. `daily_hours` is stable (PSI 0.004) and nothing is missing.

### Diagnosis: `T2_drift`

`T2` has the same two calendar effects plus two real problems:

1. **`daily_hours` shift (PSI 4.411).** The mean rises from 5.28 to 7.40. Every non-zero value is exactly 1.4 times its `T1` value. Real overtime would vary between people, so in production this pattern would point to a scaling or logging error in the timesheet feed. Here it is the +40% shift injected by `scripts/seed_data.py`.
2. **Missing `enps_score` (15.0%, 3,117 rows).** The gaps affect 96% of employees rather than one group, which points to values being lost during survey ingestion.

Changing one fault at a time shows which one affects the model:

| Input to the model | Mean churn probability | Rows flagged |
| :--- | :---: | :---: |
| `T1` (no faults) | `0.68%` | 27 |
| `T1` + missing eNPS only | `0.65%` | 27 |
| `T1` + hours shift only | `0.49%` | 14 |
| `T2` (both faults) | `0.49%` | 16 |

The hours shift causes nearly all of the change, and it **lowers** the predicted risk, so employees at risk could be missed without any error appearing.

### Why inference still succeeds on `T2`

The column names and types are unchanged, so the MLflow signature still matches. The model pipeline fills missing `enps_score` values with the training median, and `daily_hours` of 10 or 11 is a valid number. Nothing raises an exception, which is why input monitoring is needed. Prediction drift alone would not have caught `T2`: its PSI (0.098) is close to that of `T1` (0.082).

### Recommended remediation

1. **Hold the `T2` scores** and do not start retention actions from them.
2. **Fix the upstream feeds first:** check the timesheet scaling and the eNPS ingestion, then reload the data and score the batch again.
3. **Add a data-quality gate before inference** that stops a batch when more than 5% of `enps_score` is missing or the mean of `daily_hours` jumps.
4. **Do not retrain on `T2`:** the model would learn from faulty data. Retrain only if the higher hours turn out to be real and labels are available.

### Known limitation

Each batch is scored without earlier data, so the 7-day and 30-day features are incomplete on its first days. For `T1`, adding the `T0` history changed the number of flagged rows from 27 to 38.

### Grafana Dashboard Screenshots

**Healthy batch (`T1_normal`): STABLE, no alerts firing**

![T1 dashboard](images/grafana_T1_normal_dashboard.png)
![T1 alert rules](images/grafana_T1_normal_alerts.png)

**Drift and data-quality alerts (`T2_drift`): both rules firing**

![T2 dashboard](images/grafana_T2_drift_dashboard.png)
![T2 alert rules](images/grafana_T2_drift_alerts.png)
