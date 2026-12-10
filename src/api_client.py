"""Optional cross-check against the deployed MLOps model service (mlops/api.py).

Enabled only when the environment variable CROP_API_URL is set (e.g. http://127.0.0.1:8000). The local models stay
the source of the app's recommendation; the served @champion answer is shown next to it. Any failure (service down,
timeout, bad response) returns None after one retry with backoff, so the app never depends on the service.
"""
from __future__ import annotations

import json
import logging
import os
import time

import requests

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TIMEOUT = 3.0
RETRIES = 1
BACKOFF_BASE = 0.3

log = logging.getLogger("crop.api_client")


def champion_top3(values: dict, session=None) -> dict | None:
    base = os.environ.get("CROP_API_URL", "").rstrip("/")
    if not base or any(values.get(f) is None for f in FEATURES):
        return None
    sess = session or requests
    body = {f: float(values[f]) for f in FEATURES}
    for attempt in range(1, RETRIES + 2):
        t0 = time.perf_counter()
        try:
            r = sess.post(f"{base}/predict", json=body, timeout=TIMEOUT)
            ok = r.status_code == 200
            data = r.json() if ok else None
            outcome = "ok" if ok else f"http_{r.status_code}"
        except (requests.RequestException, ValueError) as exc:
            ok, data, outcome = False, None, type(exc).__name__
        log.info(json.dumps({"event": "model_api_call", "attempt": attempt, "outcome": outcome,
                             "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}))
        if ok and data and data.get("top3"):
            return data
        if attempt <= RETRIES:
            time.sleep(BACKOFF_BASE * 2 ** (attempt - 1))
    return None


def model_name(session=None) -> str:
    base = os.environ.get("CROP_API_URL", "").rstrip("/")
    try:
        card = (session or requests).get(f"{base}/model", timeout=TIMEOUT).json()
        return f"{card['name']} v{card['version']}"
    except Exception:
        return "crop-recommender"
