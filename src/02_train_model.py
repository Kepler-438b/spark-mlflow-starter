"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

TODO (Student Deliverable):
1. Load the labeled entity spine `(emp_id, event_timestamp, churned_within_30d)`
   from `--entity-input` (`data/raw_T0_train.parquet`).
2. Pull point-in-time-correct training features via `FeatureStore.get_historical_features(...)`.
3. Split strictly by time using `--cutoff-date` (e.g. train < cutoff, val >= cutoff)
   — NEVER use random `train_test_split` on temporal employee data!
4. Train candidate models explored in `notebooks/sandbox.ipynb` (e.g., Logistic Regression
   baseline vs. LightGBM classifier inside a scikit-learn preprocessing `Pipeline`).
   Note: The real 200-day Cloudflare R2 dataset has an imbalanced ~1–2% 30-day churn rate,
   so consider `class_weight="balanced"` / `scale_pos_weight` and decision-threshold tuning
   for `business_profit_eur`.
5. Evaluate on the temporal validation set:
   - `roc_auc`
   - `f1`
   - `business_profit_eur` (`TP * 13_000 - FP * 2_000`, assuming EUR 15,000 replacement cost
     saved per retained churner minus EUR 2,000 retention incentive per flagged employee).
6. Log parameters, metrics, a feature-importance Matplotlib PNG artifact, and model
   input/output signature (`mlflow.models.infer_signature`) to MLflow.
7. Compare candidate against the current `models:/<model_name>@<champion_alias>` (if one
   exists); if better (e.g., higher `business_profit_eur` or `roc_auc`), register the new
   version and move the `@champion` alias via `MlflowClient().set_registered_model_alias(...)`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

# Allow `python src/02_train_model.py` from the project root (as `make train` does).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import Settings  # noqa: E402
from src.common.training import (  # noqa: E402
    FEATURES,
    TARGET,
    best_profit_threshold,
    build_lightgbm,
    build_logistic_regression,
    evaluate,
    feature_importance,
    fetch_training_frame,
    load_entity_spine,
    model_params,
    plot_feature_importance,
    temporal_split,
    with_threshold,
)

RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0
PRIMARY_METRIC = "business_profit_eur"
TIEBREAK_METRIC = "roc_auc"
# MLflow 3 saves scikit-learn models with skops, which only loads types on an allow-list.
# The exact helper types inside a fitted pipeline differ between scikit-learn / LightGBM
# versions, so the list is read from the model we have just trained ourselves. MLflow stores
# it with the model, so Milestone 3 can load `models:/...@champion` without extra arguments.


def skops_trusted_types(model: object) -> list[str]:
    """Types skops needs to be told are safe for this (self-trained) model."""
    import skops.io

    return sorted(skops.io.get_untrusted_types(data=skops.io.dumps(model)))


def train_and_log_candidate(
    family: str,
    pipeline,
    split,
    cutoff_date: str,
    training_rows: int,
) -> dict[str, object]:
    """Fit one model family, tune its threshold for profit and log everything to MLflow."""
    with mlflow.start_run(run_name=family) as run:
        pipeline.fit(split.X_train, split.y_train)
        val_proba = pipeline.predict_proba(split.X_val)[:, 1]
        threshold, _ = best_profit_threshold(split.y_val.to_numpy(), val_proba)
        metrics = evaluate(split.y_val.to_numpy(), val_proba, threshold)
        # Also log the default 0.5 threshold so the effect of tuning is visible in the UI.
        default = evaluate(split.y_val.to_numpy(), val_proba, 0.5)
        metrics["f1_at_0_5"] = default["f1"]
        metrics["business_profit_eur_at_0_5"] = default[PRIMARY_METRIC]

        mlflow.set_tags({"model_family": family, "milestone": "M2"})
        mlflow.log_params(
            {
                "model_family": family,
                "cutoff_date": cutoff_date,
                "decision_threshold": threshold,
                "n_features": len(FEATURES),
                "features": ",".join(FEATURES),
                "training_rows_total": training_rows,
                "train_rows": len(split.X_train),
                "val_rows": len(split.X_val),
                "train_positive_rate": round(float(split.y_train.mean()), 5),
                "val_positive_rate": round(float(split.y_val.mean()), 5),
                "imputer_numeric": "median",
                "imputer_categorical": "most_frequent",
                **{f"model__{k}": v for k, v in model_params(pipeline).items()},
            }
        )
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            importance = feature_importance(pipeline)
            png = plot_feature_importance(
                importance,
                f"{family}: feature importance",
                tmp_dir / f"feature_importance_{family}.png",
            )
            mlflow.log_artifact(str(png), artifact_path="plots")
            features_json = tmp_dir / "feature_list.json"
            features_json.write_text(json.dumps(FEATURES, indent=2))
            mlflow.log_artifact(str(features_json))

        final_model = with_threshold(pipeline, threshold)
        input_example = split.X_val.head(5)
        signature = infer_signature(input_example, final_model.predict(input_example))
        model_info = mlflow.sklearn.log_model(
            sk_model=final_model,
            name="model",
            signature=signature,
            input_example=input_example,
            skops_trusted_types=skops_trusted_types(final_model),
        )

        print(
            f"[{family}] threshold={threshold:.2f} roc_auc={metrics['roc_auc']:.4f} "
            f"f1={metrics['f1']:.4f} profit=EUR {metrics[PRIMARY_METRIC]:,.0f}"
        )
        return {
            "family": family,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "metrics": metrics,
        }


def champion_score(
    client: MlflowClient,
    model_name: str,
    champion_alias: str,
    split,
) -> dict[str, float] | None:
    """Score the current @champion on the SAME validation set (None if no champion exists)."""
    try:
        version = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException:
        return None

    try:
        champion = mlflow.sklearn.load_model(f"models:/{model_name}@{champion_alias}")
        proba = champion.predict_proba(split.X_val)[:, 1]
        threshold = float(getattr(champion, "threshold", 0.5))
        metrics = evaluate(split.y_val.to_numpy(), proba, threshold)
        print(f"Current @{champion_alias}: v{version.version}, re-scored on validation set.")
        return metrics
    except Exception as exc:  # e.g. the champion expects a different feature set
        print(f"Could not re-score @{champion_alias} ({exc}); using its logged metrics.")
        if not version.run_id:
            return None
        logged = client.get_run(version.run_id).data.metrics
        if PRIMARY_METRIC not in logged:
            return None
        return {
            PRIMARY_METRIC: logged[PRIMARY_METRIC],
            TIEBREAK_METRIC: logged.get(TIEBREAK_METRIC, float("-inf")),
        }


def is_better(challenger: dict[str, float], champion: dict[str, float] | None) -> bool:
    """Higher business profit wins; ROC-AUC breaks an exact tie."""
    if champion is None:
        return True
    key = (challenger[PRIMARY_METRIC], challenger[TIEBREAK_METRIC])
    champion_key = (champion[PRIMARY_METRIC], champion.get(TIEBREAK_METRIC, float("-inf")))
    return key > champion_key


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    # 1-2. Labeled entity spine + point-in-time-correct features from Feast.
    entity_df = load_entity_spine(entity_input)
    training_df = fetch_training_frame(entity_df, feast_repo)
    if training_df[TARGET].isna().any():
        raise ValueError("Target column has missing values after the Feast join.")

    # 3. Strict chronological split.
    split = temporal_split(training_df, cutoff_date)
    print(
        f"Train: {len(split.X_train):,} rows ({int(split.y_train.sum()):,} positives) | "
        f"Val: {len(split.X_val):,} rows ({int(split.y_val.sum()):,} positives)"
    )

    # 4-6. Train and log each candidate family.
    positives = max(int(split.y_train.sum()), 1)
    scale_pos_weight = (len(split.y_train) - positives) / positives
    candidates = [
        train_and_log_candidate(
            "logistic_regression",
            build_logistic_regression(),
            split,
            cutoff_date,
            len(training_df),
        ),
        train_and_log_candidate(
            "lightgbm",
            build_lightgbm(scale_pos_weight=scale_pos_weight),
            split,
            cutoff_date,
            len(training_df),
        ),
    ]
    best = max(
        candidates,
        key=lambda c: (c["metrics"][PRIMARY_METRIC], c["metrics"][TIEBREAK_METRIC]),
    )
    print(f"Best challenger: {best['family']} (run {best['run_id']})")

    # 7. Automated champion gate.
    current = champion_score(client, model_name, champion_alias, split)
    if not is_better(best["metrics"], current):
        print(
            f"Challenger profit EUR {best['metrics'][PRIMARY_METRIC]:,.0f} does not beat "
            f"@{champion_alias} (EUR {current[PRIMARY_METRIC]:,.0f}). Champion unchanged."
        )
        client.set_tag(best["run_id"], "promoted", "false")
        return

    version = mlflow.register_model(best["model_uri"], model_name)
    client.set_registered_model_alias(model_name, champion_alias, version.version)
    client.set_model_version_tag(model_name, version.version, "model_family", best["family"])
    client.set_model_version_tag(
        model_name,
        version.version,
        PRIMARY_METRIC,
        f"{best['metrics'][PRIMARY_METRIC]:.0f}",
    )
    client.set_tag(best["run_id"], "promoted", "true")
    previous = "none" if current is None else f"EUR {current[PRIMARY_METRIC]:,.0f}"
    print(
        f"Promoted {model_name} v{version.version} ({best['family']}) to @{champion_alias}: "
        f"profit EUR {best['metrics'][PRIMARY_METRIC]:,.0f} vs previous {previous}."
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )
