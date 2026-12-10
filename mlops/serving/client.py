"""Resilient MLOps API client with timeout, exponential backoff retries, fallback, and latency logging."""
from __future__ import annotations

import logging
import os
import time
from typing import Any

import requests

logger = logging.getLogger("mlops.serving.client")


def call_mlops_predict(
    values: dict[str, Any],
    api_url: str | None = None,
    timeout: float | None = None,
    max_retries: int = 2,
    backoff_base_sec: float = 0.2,
    top_k: int = 3,
    session=None,
) -> dict[str, Any] | None:
    """Call the FastAPI /predict endpoint with timeout and retries; return None so caller can fall back."""
    base_url = (api_url or os.getenv("MLOPS_API_URL", "")).strip().rstrip("/")
    if not base_url:
        return None
    req_timeout = timeout if timeout is not None else float(os.getenv("MLOPS_API_TIMEOUT", "2.5"))
    required = ("N", "P", "K", "temperature", "humidity", "ph", "rainfall")
    if any(values.get(k) is None for k in required):
        return None

    payload = {k: float(values[k]) for k in required}
    payload["top_k"] = int(top_k)
    sess = session or requests
    url = f"{base_url}/predict"

    t_start = time.perf_counter()
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = sess.post(url, json=payload, timeout=req_timeout)
            if resp.status_code == 200:
                data = resp.json()
                latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                logger.info("mlops_api_call outcome=ok attempt=%d latency_ms=%.2f", attempt + 1, latency_ms)
                return data
            last_err = f"http_{resp.status_code}"
        except Exception as exc:
            last_err = type(exc).__name__

        if attempt < max_retries:
            time.sleep(backoff_base_sec * (2 ** attempt))

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    logger.warning("mlops_api_call outcome=fallback_local error=%s latency_ms=%.2f", last_err, latency_ms)
    return None
