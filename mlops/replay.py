"""Replay traffic against a running API (standard library only, so it runs anywhere).

    python -m mlops.replay --url http://localhost:8000 --mode normal  --n 300
    python -m mlops.replay --url http://localhost:8000 --mode drifted --n 300

normal  : rows sampled from the real dataset with small measurement noise, plus 2% malformed requests
drifted : the same rows shifted the way a hotter, drier season would shift them
          (temperature +6 C, humidity -25 points, rainfall x0.4), i.e. inputs unlike the training data
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from .common import load_params, p

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def make_rows(mode: str, n: int, seed: int) -> list[dict]:
    params = load_params()
    df = pd.read_csv(p(params["data"]["path"]))
    rng = np.random.default_rng(seed)
    s = df.sample(n, replace=True, random_state=seed)[FEATURES].reset_index(drop=True).astype(float)
    s += rng.normal(0, 0.02, s.shape) * s.std().to_numpy()        # sensor noise
    if mode == "drifted":
        s["temperature"] += 6
        s["humidity"] = (s["humidity"] - 25).clip(5, 100)
        s["rainfall"] *= 0.4
    s[["N", "P", "K", "rainfall"]] = s[["N", "P", "K", "rainfall"]].clip(lower=0)
    s["humidity"] = s["humidity"].clip(0, 100)
    rows = s.round(3).to_dict("records")
    if mode == "normal":                                          # a few malformed client requests
        for i in rng.choice(n, size=max(1, n // 50), replace=False):
            rows[i] = {**rows[i], "ph": 19.0}
    return rows


def post(url: str, body: dict, timeout: float = 5.0) -> tuple[int, dict]:
    req = urllib.request.Request(url + "/predict", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--mode", choices=["normal", "drifted"], default="normal")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    codes: dict[int, int] = {}
    sources: dict[str, int] = {}
    for row in make_rows(a.mode, a.n, a.seed):
        code, body = post(a.url, row)
        codes[code] = codes.get(code, 0) + 1
        if body:
            sources[body["source"]] = sources.get(body["source"], 0) + 1
    print(f"replayed {a.n} {a.mode} requests -> status {codes}, source {sources}")
    return 0 if codes.get(200, 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
