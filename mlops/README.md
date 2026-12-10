# MLOps layer - AI-Based Smart Crop Recommendation

**Project type (A): full pipeline on the existing mini project** - real data -> preprocessing -> tracked experiments ->
quality gate -> model registry -> containerised API -> monitoring, automated in GitHub Actions.
The Streamlit app in the project root is unchanged except for an optional call to the deployed model (`CROP_API_URL`)
and retries/logging around its external API calls.

## Results (measured, `python -m mlops.train`)

Data: `data/crop_recommendation.csv`, 2,200 rows, 22 crops x 100, 7 numeric features, 0 missing, 0 duplicates,
SHA-256 `808e1d84a544647f...` (manifest: `mlops/data_manifest.json`).

**Split (why not random):** the dataset is so cleanly clustered that a random split mostly tests memorisation. Inside
each crop the rows are grouped into 5 k-means clusters and **one whole cluster per crop is held out** (425 test rows,
1,775 train, 0 shared clusters). CV uses `StratifiedGroupKFold` on the same clusters.

Candidates (training split, 5-fold cluster-grouped CV, ranked by macro-F1):

| Candidate | Family | CV macro-F1 | CV top-3 | CV worst-crop recall |
|---|---|---|---|---|
| **random_forest[n_estimators=300,max_depth=12]** | tree ensemble (bagging) | **0.9890 ± 0.0056** | 1.0000 | 0.845 |
| random_forest[n_estimators=300,max_depth=None] | tree ensemble (bagging) | 0.9887 ± 0.0057 | 1.0000 | 0.845 |
| naive_bayes[var_smoothing=1e-09] | probabilistic | 0.9871 ± 0.0112 | 1.0000 | 0.834 |
| xgboost[n_estimators=200,max_depth=6] | tree ensemble (boosting) | 0.9788 ± 0.0129 | 0.9989 | 0.822 |
| xgboost[n_estimators=200,max_depth=4] | tree ensemble (boosting) | 0.9773 ± 0.0100 | 0.9989 | 0.824 |
| svm[C=10.0] | kernel | 0.9722 ± 0.0125 | 1.0000 | 0.705 |
| svm[C=1.0] | kernel | 0.9710 ± 0.0116 | 1.0000 | 0.719 |
| logreg[C=10.0] | linear | 0.9599 ± 0.0164 | 1.0000 | 0.637 |
| knn[n_neighbors=5] | instance-based | 0.9573 ± 0.0135 | 0.9897 | 0.590 |
| logreg[C=1.0] | linear | 0.9464 ± 0.0208 | 0.9988 | 0.587 |
| knn[n_neighbors=15] | instance-based | 0.9433 ± 0.0118 | 0.9954 | 0.472 |
| logreg[C=0.1] | linear | 0.9089 ± 0.0375 | 0.9842 | 0.385 |

Champion on the held-out clusters (used once, for the gate):

| Gate check (fixed before the first run) | Threshold | Champion | Result |
|---|---|---|---|
| top-3 accuracy (the app shows 3 crops) | >= 0.95 | 1.0000 | pass |
| macro-F1 | >= 0.90 | 0.9948 | pass |
| worst single-crop recall | >= 0.70 | 0.9091 (rice) | pass |
| low-water site told to grow a high-water crop | <= 1 % | 0 / 111 | pass |

Accuracy 0.9953 (423 / 425). For comparison only, the same model on a random stratified split: F1 0.9929. Honest
reading: on this very separable dataset the harder split does not lower the test score, but grouped CV does show weaker
folds (worst-crop recall 0.845), and the scores say nothing about accuracy on real farms.

**Gate history** (also in the commit messages): run 1 passed but model logging crashed (MLflow 3.18 skops
serialisation), nothing registered; a logistic-regression subset experiment passed and was wrongly registered as v2
(fixed: subset/drill runs can no longer register); the shuffled-labels drill failed all four checks (top-3 0.1318,
F1 0.0463) and exited 1; full runs register a new version and move `@champion`. Thresholds were never changed.

## One-click run

```bash
# local (Python 3.11)
python -m venv .venv && .venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r mlops/requirements-train.txt -c mlops/requirements-lock.txt
python -m mlops.data --verify        # data hash matches the manifest
python -m mlops.analysis             # stats + plots -> mlops/reports/
python -m mlops.train                # CV, MLflow, gate, registry; exit 1 if the gate fails
python -m pytest mlops/tests         # 40 tests
uvicorn mlops.api:app --port 8000 --no-access-log   # http://127.0.0.1:8000/docs
mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db   # http://127.0.0.1:5000

# Docker (pipeline + gate run inside the build; API + MLflow UI)
docker compose -f mlops/docker-compose.yml up --build

# traffic + monitoring (exit 1 when an alert fires)
python -m mlops.replay --mode normal  --n 300 && python -m mlops.monitor --last 300 --name normal
python -m mlops.replay --mode drifted --n 300 && python -m mlops.monitor --last 300 --name drifted
python -m mlops.train --shuffle-labels   # failure drill: must exit 1
python -m mlops.secret_scan              # exit 1 on a credential in a tracked file
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | body `{N,P,K,temperature,humidity,ph,rainfall}` -> top-3 crops, `source` (`model`/`fallback`), model version, warnings, latency |
| GET | `/health` | liveness |
| GET | `/ready` | 200 when the champion is loaded, 503 otherwise (predictions then come from the fallback) |
| GET | `/model` | model card: registry name/version, run id, git commit, data SHA-256, test metrics, gate |
| GET | `/metrics` | Prometheus: request counter by status/source, latency histogram, fallback counter, model version |

Invalid input -> 422 (and logged). If the model cannot load or raises, `/predict` answers from the nearest per-crop
median profile of the training data and labels the response `fallback`. Each request is one JSON log line with only
the 7 numeric inputs - no IP address, location or user agent.

## Monitoring (measured locally against champion v5, 300 requests each)

| Traffic | p50 / p95 / p99 latency | error rate | max PSI | monitor |
|---|---|---|---|---|
| normal (dataset rows + noise, 2 % malformed) | 20.1 / 23.3 / 24.9 ms | 0.000 | 0.074 (K) | OK, exit 0 |
| drifted (temp +6 C, humidity -25, rainfall x0.4) | 20.2 / 22.6 / 30.5 ms | 0.000 | 4.108 (humidity) | 3 drift alerts, exit 1 |

Fallback check (model file deliberately corrupted): `/ready` 503, `/predict` still answers (rice, jute, coffee) with
`source=fallback`, `crop_api_fallback_total` = 1.

Alert thresholds (params.yaml): PSI > 0.25, p95 > 250 ms, error rate > 5 %.

## Where each MLOps practice lives

| Practice | Where |
|---|---|
| Parameters (seed, split, grid, gate, registry) | `mlops/params.yaml` |
| Data versioning | `mlops/data_manifest.json` (SHA-256), `mlops/data.py --verify`, `.gitattributes` (LF bytes on every OS) |
| Preprocessing + justification | `mlops/features.py`, `mlops/analysis.py` -> `mlops/reports/analysis.json`, `reports/figures/` |
| Experiment tracking | `mlops/train.py` -> MLflow (`mlops/mlflow.db`, `mlops/mlruns/`): params, metrics, plots, data hash, git commit |
| Model registry | MLflow Model Registry `crop-recommender`, alias `@champion` |
| Quality gate | `mlops/train.py` `gate_check`, thresholds in `params.yaml`, report `mlops/reports/gate.json` |
| Tests | `mlops/tests/` (data, preprocessing, model gate, API, monitor, secrets, HTTP integration) + existing `tests/` |
| Serving | `mlops/api.py` (FastAPI) |
| Monitoring | `mlops/monitor.py`, `mlops/replay.py`, `/metrics`, reports in `mlops/reports/monitoring/` |
| Reproducibility | `mlops/requirements-*.txt`, `mlops/requirements-lock.txt`, `mlops/Dockerfile`, `mlops/docker-compose.yml` |
| Secrets | env vars only, `.env` git-ignored, `.env.example`, `mlops/secret_scan.py` |
| CI | `.github/workflows/mlops.yml` |
| App integration | `src/http_utils.py` (timeouts, retry + backoff, call log), `src/api_client.py` (`CROP_API_URL`) |

## Limitations

The dataset is a derived Kaggle table (undocumented N/P/K units, unverified provenance); high scores reflect how
separable it is, not field performance. The fallback is a simple nearest-profile rule. Drift is checked on inputs only:
there are no ground-truth labels in production, so model accuracy after deployment is not measured.
