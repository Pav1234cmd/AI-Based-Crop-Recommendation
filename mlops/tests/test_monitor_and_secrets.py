"""Monitoring maths + alerting, and the secret scanner (with a planted fake key)."""
import json

import numpy as np

from mlops import monitor, secret_scan

CFG = {"psi_alert": 0.25, "latency_p95_ms_alert": 250, "error_rate_alert": 0.05}


def _reference(rng):
    x = rng.normal(25, 3, 5000)
    edges = list(np.unique(np.quantile(x, np.linspace(0, 1, 11))))
    return {"features": ["temperature"], "psi_edges": {"temperature": edges},
            "psi_expected": {"temperature": monitor.bin_fractions(x, edges)}}


def _rows(values, status=200, latency=10.0, source="model"):
    return [{"endpoint": "/predict", "status": status, "source": source, "latency_ms": latency,
             "inputs": {"temperature": float(v)}} for v in values]


def test_psi_is_zero_for_identical_and_large_for_shifted():
    e = [0.1] * 10
    assert monitor.psi(e, e) == 0
    assert monitor.psi(e, [0.5, 0.5] + [0] * 8) > 1


def test_no_alert_on_matching_traffic():
    rng = np.random.default_rng(1)
    rep = monitor.analyse(_rows(rng.normal(25, 3, 400)), _reference(rng), CFG)
    assert rep["alerts"] == [] and rep["psi"]["temperature"] < 0.1


def test_drift_latency_and_errors_raise_alerts():
    rng = np.random.default_rng(2)
    ref = _reference(rng)
    assert any("drift" in a for a in monitor.analyse(_rows(rng.normal(31, 3, 400)), ref, CFG)["alerts"])
    assert any("latency" in a for a in monitor.analyse(_rows(rng.normal(25, 3, 100), latency=900), ref, CFG)["alerts"])
    rows = _rows(rng.normal(25, 3, 90)) + _rows(rng.normal(25, 3, 10), source="fallback")
    assert any("error rate" in a for a in monitor.analyse(rows, ref, CFG)["alerts"])


def test_monitor_cli_exit_codes(tmp_path):
    rng = np.random.default_rng(3)
    ref = tmp_path / "reference.json"; ref.write_text(json.dumps(_reference(rng)))
    log = tmp_path / "requests.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in _rows(rng.normal(25, 3, 200))))
    assert monitor.main(["--log", str(log), "--reference", str(ref), "--name", "ok", "--report-dir", str(tmp_path)]) == 0
    log.write_text("\n".join(json.dumps(r) for r in _rows(rng.normal(35, 3, 200))))
    assert monitor.main(["--log", str(log), "--reference", str(ref), "--name", "drift", "--report-dir", str(tmp_path)]) == 1


def test_secret_scan_catches_a_planted_key_and_passes_clean_files(tmp_path, capsys):
    planted = tmp_path / "leak.env"
    fake = "3f9c2a7be41d8806" + "c5e2a9f71b3d4c60"            # split so this test file itself stays clean
    planted.write_text(f"OPENWEATHER_API_KEY={fake}\n")
    assert secret_scan.main([str(planted)]) == 1
    assert fake not in capsys.readouterr().out, "the scanner must never print the secret"
    clean = tmp_path / "ok.py"
    clean.write_text('key = os.environ.get("OPENWEATHER_API_KEY", "")\nOPENWEATHER_API_KEY=your_key_here\n')
    assert secret_scan.main([str(clean)]) == 0
