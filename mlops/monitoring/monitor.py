"""Operational monitor: latency percentiles, error/fallback rates, and PSI feature drift alerts."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from mlops.pipeline.common import load_params, resolve_path


def _parse_edge(val: Any) -> float:
    if val == "-inf":
        return -np.inf
    if val == "inf":
        return np.inf
    return float(val)


def compute_psi(actual_values: np.ndarray, bin_edges: list[Any], expected_props: list[float]) -> float:
    """Compute Population Stability Index (PSI) between expected training bins and actual traffic."""
    if len(actual_values) == 0:
        return 0.0
    edges = np.array([_parse_edge(e) for e in bin_edges], dtype=float)
    counts, _ = np.histogram(actual_values, bins=edges)
    actual_props = np.clip(counts / max(len(actual_values), 1), 1e-6, None)
    actual_props = actual_props / actual_props.sum()
    expected = np.clip(np.array(expected_props, dtype=float), 1e-6, None)
    expected = expected / expected.sum()

    psi = 0.0
    for a, e in zip(actual_props, expected):
        psi += float((a - e) * math.log(a / e))
    return float(psi)


def analyze_logs(
    log_path: Path,
    baseline_path: Path,
    monitoring_cfg: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Evaluate latency, error rate, fallback rate, and per-feature PSI against alert thresholds."""
    if not log_path.exists():
        raise FileNotFoundError(f"Request log not found: {log_path}")
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline stats not found: {baseline_path}")

    records = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise ValueError(f"Request log is empty: {log_path}")

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    latencies = np.array([float(r["latency_ms"]) for r in records], dtype=float)
    n_total = len(records)
    n_errors = sum(1 for r in records if r.get("status") == "error")
    n_fallbacks = sum(1 for r in records if bool(r.get("fallback_used")))

    error_rate = n_errors / n_total
    fallback_rate = n_fallbacks / n_total
    p50_ms = float(np.percentile(latencies, 50))
    p95_ms = float(np.percentile(latencies, 95))
    p99_ms = float(np.percentile(latencies, 99))
    mean_ms = float(np.mean(latencies))

    psi_warn = float(monitoring_cfg["psi_warning_threshold"])
    psi_alert = float(monitoring_cfg["psi_alert_threshold"])
    feature_psi: dict[str, dict[str, Any]] = {}
    alerts: list[str] = []

    for feat, fstats in baseline["features"].items():
        vals = np.array(
            [float(r["features"][feat]) for r in records if feat in (r.get("features") or {})],
            dtype=float,
        )
        psi_val = compute_psi(vals, fstats["bin_edges"], fstats["expected_props"])
        status = "ALERT" if psi_val >= psi_alert else ("WARN" if psi_val >= psi_warn else "OK")
        feature_psi[feat] = {
            "psi": round(psi_val, 4),
            "status": status,
            "actual_mean": round(float(vals.mean()), 3) if len(vals) else None,
            "train_mean": round(float(fstats["mean"]), 3),
        }
        if psi_val >= psi_alert:
            alerts.append(f"Drift ALERT on feature '{feat}': PSI={psi_val:.4f} >= {psi_alert}")

    if error_rate > float(monitoring_cfg["max_error_rate"]):
        alerts.append(f"Error rate ALERT: {error_rate:.4f} > {monitoring_cfg['max_error_rate']}")
    if fallback_rate > float(monitoring_cfg["max_fallback_rate"]):
        alerts.append(f"Fallback rate ALERT: {fallback_rate:.4f} > {monitoring_cfg['max_fallback_rate']}")
    if p95_ms > float(monitoring_cfg["max_p95_latency_ms"]):
        alerts.append(f"Latency ALERT: p95={p95_ms:.2f}ms > {monitoring_cfg['max_p95_latency_ms']}ms")

    report = {
        "total_requests": n_total,
        "error_rate": round(error_rate, 4),
        "fallback_rate": round(fallback_rate, 4),
        "latency_ms": {
            "mean": round(mean_ms, 3),
            "p50": round(p50_ms, 3),
            "p95": round(p95_ms, 3),
            "p99": round(p99_ms, 3),
        },
        "feature_psi": feature_psi,
        "max_psi": round(max(v["psi"] for v in feature_psi.values()), 4),
        "alerts": alerts,
        "status": "ALERT" if alerts else "OK",
    }
    return len(alerts) == 0, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze prediction JSONL logs for latency, errors, and PSI drift.")
    parser.add_argument("--log-path", type=str, default=None, help="Path to predictions JSONL log.")
    parser.add_argument("--baseline-path", type=str, default=None, help="Path to baseline_stats.json.")
    parser.add_argument("--params", type=str, default=None, help="Path to params.yaml.")
    args = parser.parse_args()

    cfg = load_params(args.params)
    log_path = resolve_path(args.log_path or cfg["serving"]["log_path"])
    baseline_path = resolve_path(args.baseline_path or cfg["registry"]["baseline_stats_path"])

    ok, report = analyze_logs(log_path, baseline_path, cfg["monitoring"])
    print(json.dumps(report, indent=2))
    if not ok:
        print("MONITOR ALERT FIRED -> exiting with code 1.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
