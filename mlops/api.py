"""FastAPI service for the registered champion model.

    uvicorn mlops.api:app --port 8000

Endpoints: POST /predict, GET /health (liveness), GET /ready (model loaded), GET /model (model card),
GET /metrics (Prometheus). If the model cannot be loaded or raises during prediction, /predict answers from a
safe fallback (nearest per-crop median profile from the training split, saved in reference.json) and says so
in the response, instead of crashing.

Configuration comes only from environment variables (see .env.example): MODEL_DIR, REQUEST_LOG_PATH.
Request logs are JSON lines with the 7 numeric model inputs only - no IP address, location, user agent or other
personal data.
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

REQUESTS = Counter("crop_api_requests_total", "Prediction requests", ["status", "source"])
LATENCY = Histogram("crop_api_request_latency_seconds", "Prediction latency",
                    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5))
FALLBACKS = Counter("crop_api_fallback_total", "Predictions served by the fallback", ["reason"])
MODEL_LOADED = Gauge("crop_api_model_loaded", "1 if the champion model is loaded")
MODEL_VERSION = Gauge("crop_api_model_version", "Registry version of the loaded model")


# ----------------------------------------------------------------------------------------------- logging
def _request_logger() -> logging.Logger:
    log = logging.getLogger("crop_api.requests")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    path = os.environ.get("REQUEST_LOG_PATH", str(ROOT / "mlops" / "logs" / "requests.jsonl"))
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


# ----------------------------------------------------------------------------------------------- model state
class ModelState:
    def __init__(self):
        self.pipeline = None
        self.classes: list[str] = []
        self.card: dict = {}
        self.reference: dict = {}
        self.error: str | None = None

    def load(self, model_dir: Path) -> None:
        # The reference (fallback + drift bins) is plain JSON, so it loads even when the model binary does not.
        try:
            self.reference = json.loads((model_dir / "reference.json").read_text(encoding="utf-8"))
        except Exception as exc:
            self.reference = {}
            self.error = f"reference.json not loadable: {type(exc).__name__}"
        try:
            import joblib
            self.card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
            bundle = joblib.load(model_dir / "model.joblib")
            self.pipeline, self.classes = bundle["pipeline"], list(bundle["classes"])
            clf = self.pipeline[-1]
            if hasattr(clf, "n_jobs"):   # one row per request: a thread pool per call only adds latency
                clf.set_params(n_jobs=1)
            self.error = None
            MODEL_LOADED.set(1)
            MODEL_VERSION.set(self.card.get("version", 0))
        except Exception as exc:  # missing file, incompatible library version, corrupt pickle ...
            self.pipeline = None
            self.error = f"model not loadable: {type(exc).__name__}: {exc}"
            MODEL_LOADED.set(0)

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def predict(self, X: pd.DataFrame) -> list[tuple[str, float]]:
        proba = self.pipeline.predict_proba(X[FEATURES])[0]
        order = np.argsort(-proba)[:3]
        return [(self.classes[i], float(proba[i])) for i in order]

    def fallback(self, X: pd.DataFrame) -> list[tuple[str, float]]:
        """Nearest crop profile (training medians), distances scaled by the training std. Scores are a softmax
        over negative distances: a ranking aid, explicitly NOT a calibrated probability."""
        med, std = self.reference["class_medians"], self.reference["train_std"]
        x = X.iloc[0]
        d = {c: float(np.sqrt(sum(((x[f] - m[f]) / std[f]) ** 2 for f in FEATURES))) for c, m in med.items()}
        crops = sorted(d, key=d.get)[:3]
        w = np.exp(-np.array([d[c] for c in crops]))
        w = w / w.sum()
        return [(c, float(s)) for c, s in zip(crops, w, strict=False)]


STATE = ModelState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.load(Path(os.environ.get("MODEL_DIR", ROOT / "mlops" / "model")))
    yield


app = FastAPI(title="Crop recommendation API", version="1.0.0", lifespan=lifespan,
              description="Serves the MLflow-registered @champion crop model. Probabilities show resemblance to the "
                          "training data, not a yield guarantee.")


class CropInput(BaseModel):
    N: float = Field(..., ge=0, description="soil nitrogen (dataset units, undocumented)", examples=[90])
    P: float = Field(..., ge=0, examples=[42])
    K: float = Field(..., ge=0, examples=[43])
    temperature: float = Field(..., ge=-30, le=60, description="deg C", examples=[20.9])
    humidity: float = Field(..., ge=0, le=100, description="%", examples=[82.0])
    ph: float = Field(..., ge=0, le=14, examples=[6.5])
    rainfall: float = Field(..., ge=0, description="mean monthly mm (project convention)", examples=[202.9])


class Recommendation(BaseModel):
    crop: str
    score: float


class PredictionOut(BaseModel):
    request_id: str
    top3: list[Recommendation]
    source: str                 # "model" or "fallback"
    model_version: int | None
    warnings: list[str]
    latency_ms: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(response: Response):
    if STATE.ready:
        return {"ready": True, "model_version": STATE.card.get("version")}
    response.status_code = 503
    return {"ready": False, "reason": STATE.error, "fallback_available": bool(STATE.reference)}


@app.get("/model")
def model_card():
    if not STATE.card:
        raise HTTPException(503, detail=STATE.error or "no model card")
    return STATE.card


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionOut)
def predict(inp: CropInput, request: Request):
    t0 = time.perf_counter()
    rid = uuid.uuid4().hex[:12]
    X = pd.DataFrame([inp.model_dump()], columns=FEATURES)
    warns = []
    rng = STATE.reference.get("training_ranges", {})
    for f in FEATURES:
        if f in rng and not rng[f][0] <= X.at[0, f] <= rng[f][1]:
            warns.append(f"{f}={X.at[0, f]:g} outside training range {rng[f][0]:g}-{rng[f][1]:g}")
    source, reason, status = "model", None, 200
    try:
        if not STATE.ready:
            raise RuntimeError("model not loaded")
        top = STATE.predict(X)
    except Exception as exc:
        reason = type(exc).__name__
        if not STATE.reference:
            status = 503
            _log(rid, status, "none", t0, X, None, reason)
            REQUESTS.labels(status=str(status), source="none").inc()
            raise HTTPException(503, detail="model and fallback unavailable") from exc
        top, source = STATE.fallback(X), "fallback"
        FALLBACKS.labels(reason=reason).inc()
        warns.append("served by fallback (nearest crop profile); scores are not probabilities")
    latency = (time.perf_counter() - t0) * 1000
    LATENCY.observe(latency / 1000)
    REQUESTS.labels(status=str(status), source=source).inc()
    _log(rid, status, source, t0, X, top[0][0], reason)
    return PredictionOut(request_id=rid, top3=[Recommendation(crop=c, score=round(s, 6)) for c, s in top],
                         source=source, model_version=STATE.card.get("version") if source == "model" else None,
                         warnings=warns, latency_ms=round(latency, 2))


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    """Invalid input is a client error, but it still counts in the logs and the error rate."""
    from datetime import datetime
    REQUESTS.labels(status="422", source="none").inc()
    fields = sorted({str(e["loc"][-1]) for e in exc.errors()})
    _request_logger().info(json.dumps({"ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                                       "request_id": uuid.uuid4().hex[:12], "endpoint": request.url.path,
                                       "status": 422, "source": "none", "error": "validation", "fields": fields}))
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    from fastapi.responses import JSONResponse
    _request_logger().info(json.dumps({"ts": time.time(), "event": "unhandled_error", "path": request.url.path,
                                       "error": type(exc).__name__}))
    return JSONResponse({"detail": "internal error"}, status_code=500)


def _log(rid, status, source, t0, X, top1, reason):
    from datetime import datetime
    _request_logger().info(json.dumps({
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "request_id": rid, "endpoint": "/predict",
        "status": status, "source": source, "model_version": STATE.card.get("version"),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 3), "top1": top1, "error": reason,
        "inputs": {f: float(X.at[0, f]) for f in FEATURES}}))
