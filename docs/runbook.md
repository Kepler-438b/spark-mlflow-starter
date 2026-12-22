# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Troubleshooting notes

**Windows:** GNU `make` is usually not installed, so use `.\scripts\run.ps1 -Task <task>`. In Git Bash, container paths such as `/tmp/file` are rewritten to Windows paths. Run `export MSYS_NO_PATHCONV=1` first.

**"failed to connect to the docker API":** Docker Desktop is not running. Start it and wait until the engine is ready.

**Port already in use:** change the port in `.env` (for example `POSTGRES_PORT=5433` or `MLFLOW_PORT=5001`) and run the `up` task again. This only changes the port on your computer; containers still use the original ports.

**R2 download fails with AccessDenied or finds no manifest:** check `R2_PREFIX`. The archive is under `course-2026/archives`. After editing `.env`, run `docker compose up -d spark-jupyter`, because a running container keeps the old values.

**Low disk space:** the images and build cache need more than 20 GB. `docker system df` shows the usage, and `docker builder prune` clears the build cache for all Docker projects.

**Feast registry (S3):**
- "FileSource path does not exist" from `feast plan` or `feast apply` is expected before the first `build-features` run.
- Check what is registered with `docker compose exec -T spark-jupyter feast -c feature_repo feature-views list`.
- The registry is stored at `s3://feast-offline/registry/registry.db`. If it is missing, run `build-features` again.

**Grafana alerts:**
- Alert rules are loaded at startup. After editing `drift_alerts.yml`, run `docker compose restart grafana`.
- Rules are checked every 10 seconds, so allow about 20 seconds after `monitor`.
- Pushgateway keeps the last values of each batch, so the `T2_drift` alerts keep firing until they are removed:
  ```bash
  curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift
  ```
- To photograph the healthy state, run the monitoring for `T1_normal` before `T2_drift`.

**Drift history in Postgres:** the time column is `evaluated_at` (the query in `SANITY_CHECKS.md` uses `created_at`, which does not exist):
```bash
docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c "SELECT batch_name, dataset_drift_detected, round(max_feature_psi::numeric, 3) AS max_psi, round(enps_missing_ratio::numeric, 3) AS enps_null, evaluated_at FROM drift_runs ORDER BY id;"
```

**Tests:** `test_student_skeletons_raise_not_implemented` expects Milestones 1, 3 and 4 to be unfinished, so it fails once they are implemented. With the stack running, it also adds a `T1_normal` row to `drift_runs`.
