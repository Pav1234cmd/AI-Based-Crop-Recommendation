"""Tests for PSI drift monitoring (normal vs drifted) and secret scanner detection."""
from __future__ import annotations

from mlops.monitoring.monitor import analyze_logs
from mlops.monitoring.replay_traffic import replay
from mlops.pipeline.common import load_params, resolve_path
from mlops.scripts.secret_scan import scan_directory


def test_monitor_passes_on_normal_and_alerts_on_drifted_traffic(tmp_path, monkeypatch):
    cfg = load_params()
    baseline_path = resolve_path(cfg["registry"]["baseline_stats_path"])

    normal_log = tmp_path / "normal.jsonl"
    monkeypatch.setenv("MLOPS_LOG_PATH", str(normal_log))
    replay(mode="normal", n_samples=250, log_path=normal_log, reset_log=True)
    ok_norm, rep_norm = analyze_logs(normal_log, baseline_path, cfg["monitoring"])
    assert ok_norm is True
    assert rep_norm["status"] == "OK"

    drift_log = tmp_path / "drifted.jsonl"
    monkeypatch.setenv("MLOPS_LOG_PATH", str(drift_log))
    replay(mode="drifted", n_samples=250, log_path=drift_log, reset_log=True)
    ok_drift, rep_drift = analyze_logs(drift_log, baseline_path, cfg["monitoring"])
    assert ok_drift is False
    assert rep_drift["status"] == "ALERT"
    assert rep_drift["max_psi"] >= cfg["monitoring"]["psi_alert_threshold"]


def test_secret_scan_clean_on_repo_and_catches_fake_key(tmp_path):
    assert scan_directory(resolve_path(".")) == []

    fake_file = tmp_path / "leaky_config.py"
    fake_secret = "sk-proj-" + "fakeSecretKeyForTest1234567890"
    fake_file.write_text(f'OPENAI_API_KEY = "{fake_secret}"\n', encoding="utf-8")
    findings = scan_directory(tmp_path)
    assert len(findings) >= 1
    assert findings[0]["file"] == "leaky_config.py"
