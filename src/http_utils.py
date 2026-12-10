"""Tiny shared HTTP helper: timeouts, optional retries with backoff, latency logging, and error translation.
Services inject `session` (anything with .get) so tests never touch the network."""
from __future__ import annotations

import logging
import time

import requests

DEFAULT_TIMEOUT = 10  # seconds
logger = logging.getLogger("crop_app.http")


class HTTPFailure(Exception):
    """kind in {'timeout', 'network', 'http_status', 'bad_json'}"""

    def __init__(self, kind: str, message: str, status: int | None = None, body: object = None):
        super().__init__(message)
        self.kind, self.status, self.body = kind, status, body


def get_json(url: str, params: dict | None = None, timeout: float = DEFAULT_TIMEOUT, session=None,
             headers: dict | None = None, retries: int = 0, backoff_sec: float = 0.5) -> dict:
    sess = session or requests
    last_exc: HTTPFailure | None = None
    for attempt in range(max(0, retries) + 1):
        t0 = time.perf_counter()
        try:
            resp = sess.get(url, params=params, timeout=timeout, headers=headers)
        except requests.Timeout as exc:
            last_exc = HTTPFailure("timeout", f"The request timed out after {timeout:g}s.")
            logger.warning("http_get outcome=timeout attempt=%d latency_ms=%.2f", attempt + 1, (time.perf_counter() - t0) * 1000)
            if attempt < retries:
                time.sleep(backoff_sec * (2 ** attempt))
                continue
            raise last_exc from exc
        except requests.ConnectionError as exc:
            last_exc = HTTPFailure("network", "Could not reach the service (network/connection problem).")
            logger.warning("http_get outcome=network attempt=%d latency_ms=%.2f", attempt + 1, (time.perf_counter() - t0) * 1000)
            if attempt < retries:
                time.sleep(backoff_sec * (2 ** attempt))
                continue
            raise last_exc from exc
        except requests.RequestException as exc:
            last_exc = HTTPFailure("network", f"Network error: {type(exc).__name__}.")
            logger.warning("http_get outcome=request_err attempt=%d latency_ms=%.2f", attempt + 1, (time.perf_counter() - t0) * 1000)
            if attempt < retries:
                time.sleep(backoff_sec * (2 ** attempt))
                continue
            raise last_exc from exc

        try:
            body = resp.json()
        except ValueError:
            body = None
        latency_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            last_exc = HTTPFailure("http_status", f"The service answered HTTP {resp.status_code}.", resp.status_code, body)
            logger.warning("http_get outcome=http_%d attempt=%d latency_ms=%.2f", resp.status_code, attempt + 1, latency_ms)
            if attempt < retries and resp.status_code >= 500:
                time.sleep(backoff_sec * (2 ** attempt))
                continue
            raise last_exc
        if body is None:
            raise HTTPFailure("bad_json", "The service returned a response that is not valid JSON.")
        logger.info("http_get outcome=ok attempt=%d latency_ms=%.2f", attempt + 1, latency_ms)
        return body
    assert last_exc is not None
    raise last_exc
