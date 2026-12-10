"""Tests for FastAPI serving endpoints, Prometheus metrics, JSONL logging, and safe fallback."""
from __future__ import annotations

import json

import requests
from fastapi.testclient import TestClient

from mlops.serving.app import app
from mlops.serving.client import call_mlops_predict

SAMPLE_PAYLOAD = {
    "N": 90.0,
    "P": 42.0,
    "K": 43.0,
    "temperature": 21.0,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 203.0,
    "top_k": 3,
}


def test_health_ready_model_metrics_and_predict(tmp_path, monkeypatch):
    log_file = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("MLOPS_LOG_PATH", str(log_file))
    monkeypatch.delenv("MLOPS_FORCE_FALLBACK", raising=False)

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ready = client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True

        r_model = client.get("/model")
        assert r_model.status_code == 200
        card = r_model.json()
        assert "run_id" in card and "data_sha256" in card and "git_commit" in card

        r_pred = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert r_pred.status_code == 200
        body = r_pred.json()
        assert body["fallback_used"] is False
        assert len(body["top_k"]) == 3
        assert body["top_k"][0]["crop"] == "rice"

        r_bad = client.post("/predict", json={**SAMPLE_PAYLOAD, "ph": 25.0})
        assert r_bad.status_code == 422

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "crop_api_requests_total" in r_metrics.text
        assert "crop_api_prediction_latency_seconds" in r_metrics.text

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["status"] == "ok"
    assert entry["top_crop"] == "rice"


def test_predict_falls_back_safely_when_model_fails(tmp_path, monkeypatch):
    log_file = tmp_path / "fallback_predictions.jsonl"
    monkeypatch.setenv("MLOPS_LOG_PATH", str(log_file))
    monkeypatch.setenv("MLOPS_FORCE_FALLBACK", "1")

    with TestClient(app) as client:
        r_pred = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert r_pred.status_code == 200
        body = r_pred.json()
        assert body["fallback_used"] is True
        assert body["model_name"] == "deterministic_iqr_fallback"
        assert len(body["top_k"]) == 3

    entry = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert entry["fallback_used"] is True
    assert entry["status"] == "fallback"


def test_mlops_client_retries_and_falls_back_on_failure():
    class FlakySession:
        def __init__(self, fail_times: int):
            self.fail_times = fail_times
            self.calls = 0

        def post(self, _url, json=None, timeout=None):
            self.calls += 1
            if self.calls <= self.fail_times:
                raise requests.Timeout("simulated timeout")

            class Resp:
                status_code = 200

                @staticmethod
                def json():
                    return {"top_k": [{"rank": 1, "crop": "rice", "probability": 0.99}]}

            return Resp()

    flaky_ok = FlakySession(fail_times=1)
    res_ok = call_mlops_predict(
        SAMPLE_PAYLOAD,
        api_url="http://localhost:8000",
        max_retries=2,
        backoff_base_sec=0.01,
        session=flaky_ok,
    )
    assert res_ok is not None and flaky_ok.calls == 2

    always_fail = FlakySession(fail_times=5)
    res_fail = call_mlops_predict(
        SAMPLE_PAYLOAD,
        api_url="http://localhost:8000",
        max_retries=2,
        backoff_base_sec=0.01,
        session=always_fail,
    )
    assert res_fail is None and always_fail.calls == 3
