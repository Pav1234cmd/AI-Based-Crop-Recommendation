"""Tiny shared HTTP helper: one place for timeouts, retries with exponential backoff, error translation and
call logging. Services inject `session` (anything with .get) so tests never touch the network.

Every call is logged as one JSON line (logger "crop.http"): host, path, attempt, outcome, HTTP status and latency.
Query parameters are deliberately NOT logged - they contain API keys and the farmer's coordinates.
"""
from __future__ import annotations

import json
import logging
import time
from urllib.parse import urlparse

import requests

DEFAULT_TIMEOUT = 10  # seconds
DEFAULT_RETRIES = 1   # one retry for transient failures (timeout, network, 5xx, 429)
BACKOFF_BASE = 0.5    # seconds; attempt n waits BACKOFF_BASE * 2**(n-1)

log = logging.getLogger("crop.http")


class HTTPFailure(Exception):
    """kind in {'timeout', 'network', 'http_status', 'bad_json'}"""

    def __init__(self, kind: str, message: str, status: int | None = None, body: object = None):
        super().__init__(message)
        self.kind, self.status, self.body = kind, status, body


def _retryable(exc: HTTPFailure) -> bool:
    return exc.kind in ("timeout", "network") or (exc.kind == "http_status" and ((exc.status or 0) >= 500 or exc.status == 429))


def _log(url: str, attempt: int, outcome: str, status: int | None, t0: float) -> None:
    u = urlparse(url)
    log.info(json.dumps({"event": "http_call", "host": u.netloc, "path": u.path, "attempt": attempt, "outcome": outcome,
                         "status": status, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}))


def _get_once(url, params, timeout, session, headers) -> dict:
    sess = session or requests
    try:
        resp = sess.get(url, params=params, timeout=timeout, headers=headers)
    except requests.Timeout as exc:
        raise HTTPFailure("timeout", f"The request timed out after {timeout:g}s.") from exc
    except requests.ConnectionError as exc:
        raise HTTPFailure("network", "Could not reach the service (network/connection problem).") from exc
    except requests.RequestException as exc:
        raise HTTPFailure("network", f"Network error: {type(exc).__name__}.") from exc
    try:
        body = resp.json()
    except ValueError:
        body = None
    if resp.status_code != 200:
        raise HTTPFailure("http_status", f"The service answered HTTP {resp.status_code}.", resp.status_code, body)
    if body is None:
        raise HTTPFailure("bad_json", "The service returned a response that is not valid JSON.")
    return body


def get_json(url: str, params: dict | None = None, timeout: float = DEFAULT_TIMEOUT, session=None,
             headers: dict | None = None, retries: int = DEFAULT_RETRIES) -> dict:
    """GET JSON. Transient failures are retried `retries` times with exponential backoff; client errors (4xx except
    429) and invalid JSON are not retried. Raises HTTPFailure after the last attempt; callers then use their
    fallback (another provider, or asking the farmer to type the value)."""
    for attempt in range(1, retries + 2):
        t0 = time.perf_counter()
        try:
            body = _get_once(url, params, timeout, session, headers)
        except HTTPFailure as exc:
            _log(url, attempt, exc.kind, exc.status, t0)
            if attempt <= retries and _retryable(exc):
                time.sleep(BACKOFF_BASE * 2 ** (attempt - 1))
                continue
            raise
        _log(url, attempt, "ok", 200, t0)
        return body
    raise HTTPFailure("network", "Request failed.")  # unreachable
