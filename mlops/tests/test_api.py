"""API: endpoints, validation, safe fallback, Prometheus metrics and privacy of the request log."""
import json
import os

import pytest

GOOD = {"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}


@pytest.fixture(scope="module")
def client(model_dir, tmp_path_factory):
    log = tmp_path_factory.mktemp("logs") / "requests.jsonl"
    os.environ["MODEL_DIR"] = str(model_dir)
    os.environ["REQUEST_LOG_PATH"] = str(log)
    from fastapi.testclient import TestClient

    from mlops import api
    with TestClient(api.app) as c:
        c.log_path = log
        yield c


def test_health_ready_and_model_card(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True
    card = client.get("/model").json()
    assert {"version", "run_id", "git_commit", "data_sha256"} <= set(card)


def test_predict_returns_three_ranked_crops(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "model" and len(body["top3"]) == 3
    scores = [t["score"] for t in body["top3"]]
    assert scores == sorted(scores, reverse=True) and body["top3"][0]["crop"] == "rice"


@pytest.mark.parametrize("bad", [{"ph": 19}, {"humidity": 120}, {"N": -1}, {"rainfall": "lots"}])
def test_invalid_input_is_rejected(client, bad):
    assert client.post("/predict", json={**GOOD, **bad}).status_code == 422


def test_missing_field_is_rejected(client):
    body = dict(GOOD); body.pop("K")
    assert client.post("/predict", json=body).status_code == 422


def test_out_of_training_range_warns(client):
    r = client.post("/predict", json={**GOOD, "temperature": 55})
    assert r.status_code == 200 and any("temperature" in w for w in r.json()["warnings"])


def test_model_failure_falls_back_instead_of_crashing(client, monkeypatch):
    from mlops import api

    class Broken:
        def predict_proba(self, X):
            raise MemoryError("simulated")
    monkeypatch.setattr(api.STATE, "pipeline", Broken())
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback" and body["top3"][0]["crop"] == "rice" and body["model_version"] is None


def test_not_ready_when_model_missing_but_still_answers(client, monkeypatch):
    from mlops import api
    monkeypatch.setattr(api.STATE, "pipeline", None)
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json=GOOD).json()["source"] == "fallback"


def test_503_when_model_and_fallback_are_both_missing(client, monkeypatch):
    from mlops import api
    monkeypatch.setattr(api.STATE, "pipeline", None)
    monkeypatch.setattr(api.STATE, "reference", {})
    assert client.post("/predict", json=GOOD).status_code == 503


def test_prometheus_metrics_exposed(client):
    text = client.get("/metrics").text
    assert "crop_api_requests_total" in text and "crop_api_request_latency_seconds_bucket" in text
    assert "crop_api_fallback_total" in text


def test_request_log_is_json_without_personal_data(client):
    client.post("/predict", json=GOOD)
    lines = [json.loads(x) for x in client.log_path.read_text(encoding="utf-8").splitlines() if x.startswith("{")]
    assert lines, "every request must be logged"
    for rec in lines:
        assert not {"ip", "client", "host", "user_agent", "lat", "lon", "latitude", "longitude", "place"} & set(rec)
        if "inputs" in rec:
            assert set(rec["inputs"]) == set(GOOD)
    assert any(r.get("status") == 422 for r in lines), "invalid requests are logged too"
