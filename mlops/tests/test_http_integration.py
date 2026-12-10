"""The app's external API calls (weather, soil, geocoding) go through src.http_utils.get_json:
timeouts, retry with exponential backoff on transient errors only, and a JSON log line per attempt
that never contains query parameters (API key, coordinates)."""
import json
import logging

import pytest
import requests
from src import http_utils as H


class Resp:
    def __init__(self, status, body):
        self.status_code, self._b = status, body

    def json(self):
        return self._b


class Scripted:
    """Returns/raises the scripted outcomes in order."""
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append(timeout)
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(H.time, "sleep", waits.append)
    return waits


def test_transient_timeout_is_retried_with_backoff(no_sleep):
    s = Scripted(requests.Timeout("slow"), Resp(200, {"ok": 1}))
    assert H.get_json("https://api.example.org/x", session=s, timeout=3) == {"ok": 1}
    assert s.calls == [3, 3] and no_sleep == [H.BACKOFF_BASE]


def test_backoff_doubles_and_gives_up_after_the_last_retry(no_sleep):
    s = Scripted(Resp(503, {}), Resp(503, {}), Resp(503, {}))
    with pytest.raises(H.HTTPFailure) as e:
        H.get_json("https://api.example.org/x", session=s, retries=2)
    assert e.value.status == 503 and len(s.calls) == 3
    assert no_sleep == [H.BACKOFF_BASE, H.BACKOFF_BASE * 2]


@pytest.mark.parametrize("status", [400, 401, 404])
def test_client_errors_are_not_retried(status):
    s = Scripted(Resp(status, {}))
    with pytest.raises(H.HTTPFailure):
        H.get_json("https://api.example.org/x", session=s)
    assert len(s.calls) == 1


def test_call_log_has_latency_and_outcome_but_no_query_parameters(caplog):
    s = Scripted(requests.ConnectionError("down"), Resp(200, {"ok": 1}))
    with caplog.at_level(logging.INFO, logger="crop.http"):
        H.get_json("https://api.openweathermap.org/data/2.5/weather", {"appid": "SECRETKEY123", "lat": 12.97}, session=s)
    recs = [json.loads(r.getMessage()) for r in caplog.records if r.name == "crop.http"]
    assert [r["outcome"] for r in recs] == ["network", "ok"]
    assert all("latency_ms" in r and r["host"] == "api.openweathermap.org" for r in recs)
    assert "SECRETKEY123" not in caplog.text and "12.97" not in caplog.text


# ------------------------------------------------------------------ app -> deployed model service
VALUES = {"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}


class PostSession:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def post(self, url, json=None, timeout=None):
        self.calls += 1
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def test_api_client_is_off_without_env(monkeypatch):
    from src import api_client
    monkeypatch.delenv("CROP_API_URL", raising=False)
    assert api_client.champion_top3(VALUES, session=PostSession()) is None


def test_api_client_retries_then_falls_back_to_none(monkeypatch):
    from src import api_client
    monkeypatch.setenv("CROP_API_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(api_client.time, "sleep", lambda s: None)
    s = PostSession(requests.ConnectionError("down"), requests.Timeout("slow"))
    assert api_client.champion_top3(VALUES, session=s) is None and s.calls == 2


def test_api_client_returns_served_top3(monkeypatch):
    from src import api_client
    monkeypatch.setenv("CROP_API_URL", "http://svc")
    monkeypatch.setattr(api_client.time, "sleep", lambda s: None)
    s = PostSession(Resp(503, {}), Resp(200, {"top3": [{"crop": "rice", "score": 0.97}], "source": "model"}))
    assert api_client.champion_top3(VALUES, session=s)["top3"][0]["crop"] == "rice" and s.calls == 2
