"""FastAPI serving layer with /predict, /health, /ready, /model, /metrics, safe fallback, and JSONL logging."""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from mlops.pipeline.common import load_params, resolve_path

REQUEST_COUNTER = Counter(
    "crop_api_requests_total",
    "Total API requests by endpoint, outcome status, and fallback usage.",
    ["endpoint", "status", "fallback"],
)
LATENCY_HIST = Histogram(
    "crop_api_prediction_latency_seconds",
    "Prediction request latency in seconds.",
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
PREDICTED_CROP_COUNTER = Counter(
    "crop_api_predicted_crop_total",
    "Count of top-1 predicted crops.",
    ["crop"],
)
MODEL_READY_GAUGE = Gauge(
    "crop_api_model_ready",
    "1 when the champion ML model is loaded and ready, 0 otherwise.",
)


class CropPredictRequest(BaseModel):
    N: float = Field(..., ge=0.0, le=500.0, description="Soil Nitrogen")
    P: float = Field(..., ge=0.0, le=500.0, description="Soil Phosphorus")
    K: float = Field(..., ge=0.0, le=500.0, description="Soil Potassium")
    temperature: float = Field(..., ge=-30.0, le=60.0, description="Temperature in Celsius")
    humidity: float = Field(..., ge=0.0, le=100.0, description="Relative humidity (%)")
    ph: float = Field(..., ge=0.0, le=14.0, description="Soil pH")
    rainfall: float = Field(..., ge=0.0, le=2000.0, description="Monthly rainfall (mm)")
    top_k: int = Field(default=3, ge=1, le=22, description="Number of top recommendations to return")


class CropRecommendationItem(BaseModel):
    rank: int
    crop: str
    probability: float


class CropPredictResponse(BaseModel):
    request_id: str
    top_k: list[CropRecommendationItem]
    model_name: str
    model_version: str
    run_id: str
    fallback_used: bool
    latency_ms: float


class ModelState:
    def __init__(self) -> None:
        self.cfg = load_params()
        self.bundle: dict[str, Any] | None = None
        self.model_card: dict[str, Any] = {}
        self.priors: dict[str, Any] = {}
        self.log_path: Path = resolve_path(os.getenv("MLOPS_LOG_PATH", self.cfg["serving"]["log_path"]))

    def load(self) -> None:
        rcfg = self.cfg["registry"]
        model_path = resolve_path(os.getenv("MLOPS_MODEL_PATH", rcfg["champion_model_path"]))
        card_path = resolve_path(os.getenv("MLOPS_MODEL_CARD_PATH", rcfg["model_card_path"]))
        priors_path = resolve_path(os.getenv("MLOPS_FALLBACK_PRIORS_PATH", self.cfg["serving"]["fallback_priors_path"]))

        self.bundle = joblib.load(model_path) if model_path.exists() else None
        self.model_card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
        self.priors = json.loads(priors_path.read_text(encoding="utf-8")) if priors_path.exists() else {}
        MODEL_READY_GAUGE.set(1 if self.bundle is not None else 0)

    def append_log(self, record: dict[str, Any]) -> None:
        log_path = resolve_path(os.getenv("MLOPS_LOG_PATH", str(self.log_path)))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


state = ModelState()


def fallback_predict(values: dict[str, float], priors: dict[str, Any], top_k: int) -> list[dict[str, Any]]:
    """Deterministic median/IQR distance fallback when the primary ML model is unavailable or errors."""
    crops = priors.get("crops") or {}
    features = priors.get("features") or ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    if not crops:
        return [{"rank": 1, "crop": "rice", "probability": 1.0}]

    scores = []
    for crop_name, stats in crops.items():
        dist = sum(abs(float(values[f]) - stats[f]["median"]) / max(stats[f]["iqr"], 1e-3) for f in features)
        scores.append((crop_name, float(np.exp(-0.5 * dist / len(features)))))
    total = sum(s for _, s in scores) or 1.0
    ranked = sorted(((c, s / total) for c, s in scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [{"rank": i + 1, "crop": c, "probability": round(float(p), 6)} for i, (c, p) in enumerate(ranked)]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load()
    yield


app = FastAPI(
    title="Crop Recommendation MLOps API",
    version="1.0.0",
    description=(
        "Versioned crop recommendation service with MLflow @champion model, "
        "Prometheus metrics, and safe fallback."
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    REQUEST_COUNTER.labels(endpoint="/health", status="ok", fallback="false").inc()
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, Any]:
    if state.bundle is None:
        REQUEST_COUNTER.labels(endpoint="/ready", status="not_ready", fallback="false").inc()
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    REQUEST_COUNTER.labels(endpoint="/ready", status="ok", fallback="false").inc()
    return {
        "ready": True,
        "model_name": state.bundle.get("registered_model_name"),
        "alias": state.bundle.get("alias"),
        "version": state.bundle.get("model_version"),
    }


@app.get("/model")
def model_card() -> dict[str, Any]:
    if not state.model_card:
        raise HTTPException(status_code=404, detail="Model card not found; run training pipeline first.")
    REQUEST_COUNTER.labels(endpoint="/model", status="ok", fallback="false").inc()
    return state.model_card


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=CropPredictResponse)
def predict(req: CropPredictRequest) -> CropPredictResponse:
    t0 = time.perf_counter()
    req_id = uuid.uuid4().hex[:12]
    features = state.cfg["data"]["features"]
    values = {f: float(getattr(req, f)) for f in features}
    fallback_used = False
    status = "ok"

    try:
        if os.getenv("MLOPS_FORCE_FALLBACK", "0") == "1":
            raise RuntimeError("Forced fallback test mode enabled.")
        if state.bundle is None:
            raise RuntimeError("Champion model bundle is not loaded.")
        X = np.array([[values[f] for f in state.bundle["features"]]], dtype=float)
        proba = state.bundle["model"].predict_proba(X)[0]
        classes = state.bundle["classes"]
        top_idx = np.argsort(proba)[::-1][: req.top_k]
        top_items = [
            {"rank": i + 1, "crop": str(classes[idx]), "probability": round(float(proba[idx]), 6)}
            for i, idx in enumerate(top_idx)
        ]
        model_name = str(state.bundle.get("candidate_name", "champion"))
        model_version = str(state.bundle.get("model_version", "unknown"))
        run_id = str(state.bundle.get("run_id", "unknown"))
    except Exception:
        fallback_used = True
        status = "fallback"
        top_items = fallback_predict(values, state.priors, req.top_k)
        model_name = "deterministic_iqr_fallback"
        model_version = "fallback-v1"
        run_id = "fallback"

    elapsed_sec = time.perf_counter() - t0
    latency_ms = round(elapsed_sec * 1000.0, 3)

    LATENCY_HIST.observe(elapsed_sec)
    REQUEST_COUNTER.labels(endpoint="/predict", status=status, fallback=str(fallback_used).lower()).inc()
    if top_items:
        PREDICTED_CROP_COUNTER.labels(crop=top_items[0]["crop"]).inc()

    # Structured JSONL log without any personal/PII fields
    state.append_log({
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "request_id": req_id,
        "endpoint": "/predict",
        "features": values,
        "top_crop": top_items[0]["crop"] if top_items else None,
        "top_probability": top_items[0]["probability"] if top_items else None,
        "latency_ms": latency_ms,
        "status": status,
        "fallback_used": fallback_used,
        "model_version": model_version,
        "run_id": run_id,
    })

    return CropPredictResponse(
        request_id=req_id,
        top_k=[CropRecommendationItem(**item) for item in top_items],
        model_name=model_name,
        model_version=model_version,
        run_id=run_id,
        fallback_used=fallback_used,
        latency_ms=latency_ms,
    )
