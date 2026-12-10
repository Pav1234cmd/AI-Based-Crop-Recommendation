"""Monitor the API's JSON request log: latency percentiles, error rate, fallback rate and input drift (PSI).

    python -m mlops.monitor [--log mlops/logs/requests.jsonl] [--last 300] [--name normal]

Exit code 1 when any alert fires (thresholds in params.yaml -> monitoring), so CI or a cron job can act on it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EPS = 1e-4


def bin_fractions(x: np.ndarray, edges: list[float]) -> list[float]:
    """Fraction of values per bin. Inner edges only, so values outside the training range fall in the outer bins."""
    inner = np.asarray(edges[1:-1])
    idx = np.digitize(x, inner, right=False)
    counts = np.bincount(idx, minlength=len(inner) + 1).astype(float)
    return (counts / max(len(x), 1)).tolist()


def psi(expected: list[float], actual: list[float]) -> float:
    e = np.clip(np.asarray(expected), EPS, None)
    a = np.clip(np.asarray(actual), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def read_log(path: Path, last: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("endpoint") == "/predict":
                rows.append(r)
    return rows[-last:] if last else rows


def analyse(rows: list[dict], reference: dict, cfg: dict) -> dict:
    n = len(rows)
    lat = np.array([r["latency_ms"] for r in rows if r.get("status") == 200 and "latency_ms" in r])
    server_err = sum(1 for r in rows if r.get("status", 0) >= 500)
    fallback = sum(1 for r in rows if r.get("source") == "fallback")
    invalid = sum(1 for r in rows if r.get("status") == 422)
    rep = {
        "requests": n,
        "latency_ms": {f"p{q}": (float(np.percentile(lat, q)) if len(lat) else None) for q in (50, 95, 99)},
        "error_rate": (server_err + fallback) / n if n else 0.0,     # model could not answer (5xx or fallback)
        "server_errors": server_err, "fallbacks": fallback,
        "invalid_input_rate": invalid / n if n else 0.0,
        "psi": {}, "alerts": [],
    }
    ok_inputs = [r["inputs"] for r in rows if r.get("inputs")]
    if len(ok_inputs) >= 50 and reference:
        for f in reference["features"]:
            x = np.array([i[f] for i in ok_inputs], float)
            rep["psi"][f] = round(psi(reference["psi_expected"][f], bin_fractions(x, reference["psi_edges"][f])), 4)
    else:
        rep["psi_note"] = f"drift check needs >= 50 valid requests (have {len(ok_inputs)})"
    if rep["latency_ms"]["p95"] is not None and rep["latency_ms"]["p95"] > cfg["latency_p95_ms_alert"]:
        rep["alerts"].append(f"latency p95 {rep['latency_ms']['p95']:.1f} ms > {cfg['latency_p95_ms_alert']} ms")
    if rep["error_rate"] > cfg["error_rate_alert"]:
        rep["alerts"].append(f"error rate {rep['error_rate']:.3f} > {cfg['error_rate_alert']}")
    for f, v in rep["psi"].items():
        if v > cfg["psi_alert"]:
            rep["alerts"].append(f"input drift on {f}: PSI {v:.3f} > {cfg['psi_alert']}")
    return rep


def main(argv=None) -> int:
    from .common import load_params, p, utc_now, write_json
    params = load_params()
    cfg = params["monitoring"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(p(cfg["log_path"])))
    ap.add_argument("--reference", default=str(p(params["export_dir"]) / "reference.json"))
    ap.add_argument("--last", type=int, default=None, help="only the last N /predict requests")
    ap.add_argument("--name", default="latest", help="report name: <report-dir>/<name>.json")
    ap.add_argument("--report-dir", default=str(p(params["reports_dir"]) / "monitoring"))
    a = ap.parse_args(argv)
    reference = json.loads(Path(a.reference).read_text(encoding="utf-8")) if Path(a.reference).exists() else {}
    rows = read_log(Path(a.log), a.last)
    if not rows:
        print(f"no /predict requests in {a.log}"); return 1
    rep = analyse(rows, reference, cfg) | {"generated_utc": utc_now(), "log": Path(a.log).name, "window": a.last}
    write_json(Path(a.report_dir) / f"{a.name}.json", rep)
    lat = rep["latency_ms"]
    print(f"requests={rep['requests']}  latency p50={lat['p50']:.1f}ms p95={lat['p95']:.1f}ms p99={lat['p99']:.1f}ms  "
          f"error_rate={rep['error_rate']:.3f} (5xx={rep['server_errors']}, fallback={rep['fallbacks']})  "
          f"invalid_input_rate={rep['invalid_input_rate']:.3f}")
    if rep["psi"]:
        print("PSI  " + "  ".join(f"{f}={v:.3f}" for f, v in rep["psi"].items()))
    else:
        print(rep.get("psi_note", ""))
    if rep["alerts"]:
        for al in rep["alerts"]:
            print("ALERT:", al)
        return 1
    print("OK: no alerts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
