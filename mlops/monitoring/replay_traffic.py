"""Replay normal held-out traffic or deliberately drifted traffic against the FastAPI service."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import httpx
import pandas as pd

from mlops.pipeline.common import load_params, resolve_path


def replay(
    mode: str,
    n_samples: int = 250,
    url: str | None = None,
    log_path: Path | None = None,
    reset_log: bool = True,
) -> dict:
    """Send normal or drifted requests to /predict via HTTP or in-process TestClient."""
    cfg = load_params()
    features = list(cfg["data"]["features"])
    test_csv = resolve_path(cfg["data"]["processed_dir"]) / "test.csv"
    raw_df = pd.read_csv(test_csv)
    take = min(n_samples, len(raw_df))
    df = raw_df.sample(n=take, random_state=int(cfg["seed"]), replace=False)

    target_log = log_path or resolve_path(cfg["serving"]["log_path"])
    if reset_log and target_log.exists():
        target_log.unlink()

    if mode == "drifted":
        df = df.copy()
        df["N"] = (df["N"] + 120.0).clip(upper=450.0)
        df["temperature"] = (df["temperature"] + 18.0).clip(upper=55.0)
        df["rainfall"] = (df["rainfall"] * 2.5 + 120.0).clip(upper=1800.0)
        df["ph"] = (df["ph"] + 2.5).clip(upper=13.5)

    payloads = [{f: float(row[f]) for f in features} for _, row in df.iterrows()]

    ok_count = 0
    fallback_count = 0
    if url:
        base = url.rstrip("/")
        with httpx.Client(timeout=10.0) as client:
            for p in payloads:
                r = client.post(f"{base}/predict", json=p)
                r.raise_for_status()
                body = r.json()
                ok_count += 1
                if body.get("fallback_used"):
                    fallback_count += 1
    else:
        from fastapi.testclient import TestClient
        os.environ["MLOPS_LOG_PATH"] = str(target_log)
        from mlops.serving.app import app

        with TestClient(app) as client:
            for p in payloads:
                r = client.post("/predict", json=p)
                r.raise_for_status()
                body = r.json()
                ok_count += 1
                if body.get("fallback_used"):
                    fallback_count += 1

    return {
        "mode": mode,
        "sent": len(payloads),
        "ok": ok_count,
        "fallbacks": fallback_count,
        "log_path": str(target_log),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay normal or drifted traffic for monitoring verification.")
    parser.add_argument("--mode", choices=["normal", "drifted"], required=True)
    parser.add_argument("--samples", type=int, default=250)
    parser.add_argument("--url", type=str, default=None, help="Live FastAPI base URL (omit for in-process TestClient).")
    parser.add_argument("--log-path", type=str, default=None, help="Override JSONL log output path.")
    parser.add_argument("--keep-log", action="store_true", help="Append instead of resetting log before replay.")
    args = parser.parse_args()

    res = replay(
        mode=args.mode,
        n_samples=args.samples,
        url=args.url,
        log_path=Path(args.log_path) if args.log_path else None,
        reset_log=not args.keep_log,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
