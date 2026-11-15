"""Tiny shared HTTP helper: one place for timeouts and error translation. Services inject `session`
(anything with .get) so tests never touch the network."""
from __future__ import annotations

import requests

DEFAULT_TIMEOUT = 10  # seconds


class HTTPFailure(Exception):
    """kind in {'timeout', 'network', 'http_status', 'bad_json'}"""

    def __init__(self, kind: str, message: str, status: int | None = None, body: object = None):
        super().__init__(message)
        self.kind, self.status, self.body = kind, status, body


def get_json(url: str, params: dict | None = None, timeout: float = DEFAULT_TIMEOUT, session=None,
             headers: dict | None = None) -> dict:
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
