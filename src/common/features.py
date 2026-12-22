"""Rolling features shared by Milestone 1 (offline store) and Milestone 3 (batch scoring).

Both scripts call the same function, so training and inference features cannot diverge.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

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
