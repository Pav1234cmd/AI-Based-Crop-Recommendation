# Crop Recommendation MLOps Pipeline (`24AIM54`)

End-to-end **Project Type A (Full MLOps Pipeline: Data -> Experiment Tracking -> Quality Gate -> FastAPI Serving -> Monitoring -> CI/CD)** built around the *AI-Based Smart Crop Recommendation and Organic Farming Guidance System*.

---

## Measured Pipeline Results (`stratified_group_microcluster` split)

- **Dataset:** `data/crop_recommendation.csv` (2,200 rows, 7 numeric features, 22 balanced crop classes, 0 missing/duplicates, SHA-256 `54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e`)
- **Generalisation Split:** 1,766 train / 434 held-out test using `StratifiedGroupKFold` over 110 KMeans micro-clusters (5 per crop, **0 group overlap**, min test-to-train NN distance **0.212 std**, mean **0.661 std**).
- **Statistical EDA (Training Split Only):**
  - Feature scale ratio (std max/min): **75.18x** (`ph = 0.736` vs `rainfall = 55.334`) -> justifies `StandardScaler` inside `sklearn.Pipeline` for margin/linear models.
  - One-way ANOVA across 22 crops: all 7 features significant at `p < 0.01` (`K` F=21,436.8, `humidity` F=2,377.8, `P` F=1,499.8, `N` F=741.7, `rainfall` F=486.4, `temperature` F=76.8, `ph` F=57.7).
  - PCA: PC1+PC2 capture **45.42%** variance (6 PCs capture **97.23%**).

### Candidate Comparison (5 Algorithm Families)

| Candidate | Family | CV Macro-F1 | Held-Out Accuracy | Held-Out F1 | Top-3 Acc | Min Class Recall |
|---|---|---:|---:|---:|---:|---:|
| `random_forest_depth10` (Winner / `@champion`) | `tree_ensemble` | **0.9693** | **0.9908** | **0.9908** | **1.0000** | **0.9000** |
| `random_forest_200` | `tree_ensemble` | 0.9673 | 0.9908 | 0.9908 | 1.0000 | 0.9000 |
| `gaussian_nb_smoothed` | `naive_bayes` | 0.9475 | 0.9908 | 0.9893 | 1.0000 | 0.8889 |
| `gaussian_nb_default` | `naive_bayes` | 0.9475 | 0.9908 | 0.9893 | 1.0000 | 0.8889 |
| `xgboost_hist` | `gradient_boosting` | 0.9066 | 0.9862 | 0.9869 | 1.0000 | 0.8947 |
| `svm_rbf_c10` | `kernel_margin` | 0.8130 | 0.9747 | 0.9718 | 1.0000 | 0.7778 |
| `logistic_regression_c1` | `linear` | 0.8078 | 0.9171 | 0.9183 | 0.9954 | 0.4286 |

---

## One-Click Run Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt -r mlops/requirements-train.txt

# 2. Run full pipeline (data manifest + group-disjoint split + EDA + MLflow + quality gate + @champion registration)
python -m mlops.pipeline.run_pipeline

# 3. Start FastAPI serving layer (port 8000) and MLflow UI (port 5000)
uvicorn mlops.serving.app:app --host 0.0.0.0 --port 8000
mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db --host 0.0.0.0 --port 5000

# 4. Or launch both via Docker Compose
docker compose -f mlops/docker-compose.yml up --build

# 5. Run tests, secret scan, and lint
pytest tests/ -q
pytest mlops/tests/ -v
python -m mlops.scripts.secret_scan
ruff check mlops

# 6. Traffic replay + PSI drift monitor
python -m mlops.monitoring.replay_traffic --mode normal --samples 120
python -m mlops.monitoring.monitor
python -m mlops.monitoring.replay_traffic --mode drifted --samples 120
python -m mlops.monitoring.monitor
```

---

## Serving API Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /health` | Liveness probe (`{"status": "ok"}`) |
| `GET /ready` | Readiness probe (HTTP 200 when `@champion` model loaded, 503 otherwise) |
| `GET /model` | Model card (`registered_model_name`, `alias`, `version`, `run_id`, `git_commit`, `data_sha256`, metrics) |
| `GET /metrics` | Prometheus metrics (`crop_api_requests_total`, `crop_api_prediction_latency_seconds`, `crop_api_predicted_crop_total`) |
| `POST /predict` | Top-K crop recommendations with automatic deterministic IQR fallback on model failure |

---

## Where Each MLOps Practice Lives

| MLOps Practice | Implementation File(s) |
|---|---|
| Single parameter source of truth | `mlops/params.yaml` |
| Data manifest (SHA-256) & group-disjoint split | `mlops/pipeline/data_prep.py`, `mlops/artifacts/data_manifest.json` |
| Statistical EDA & preprocessing justification | `mlops/pipeline/eda.py`, `mlops/reports/eda/` |
| Multi-family CV, MLflow tracking & `@champion` registry | `mlops/pipeline/train_and_gate.py`, `mlops/pipeline/models.py` |
| Held-out quality gate (blocks registration, exit 1) | `mlops/pipeline/train_and_gate.py` (`check_quality_gate`) |
| FastAPI serving, Prometheus `/metrics`, safe fallback | `mlops/serving/app.py` |
| App integration (timeout, exponential backoff, fallback) | `mlops/serving/client.py`, `app.py`, `src/http_utils.py` |
| Privacy-safe JSONL logging & PSI drift monitor | `mlops/monitoring/monitor.py`, `mlops/monitoring/replay_traffic.py` |
| Exact dependency pinning & lock file | `mlops/requirements-serve.txt`, `mlops/requirements-train.txt`, `mlops/requirements-lock.txt` |
| Multi-stage non-root Docker & Compose stack | `mlops/Dockerfile`, `mlops/docker-compose.yml` |
| Secret management & automated secret scan | `.env.example`, `.gitignore`, `mlops/scripts/secret_scan.py` |
| Automated testing (existing + MLOps tests) | `tests/`, `mlops/tests/` |
| GitHub Actions CI/CD pipeline | `.github/workflows/mlops-ci.yml` |
