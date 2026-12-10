"""Data stage: validate the real dataset, write a SHA-256 manifest, make the cluster-disjoint split.

    python -m mlops.data            # writes mlops/data_manifest.json and prints split statistics
    python -m mlops.data --verify   # exit 1 if the data no longer matches the committed manifest
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import clean_dataset, load_dataset, quality_report

from .common import ROOT, load_params, p, sha256_file, utc_now, write_json


def load(params: dict) -> pd.DataFrame:
    df = clean_dataset(load_dataset(p(params["data"]["path"])))
    if len(df) < params["data"]["min_rows"]:
        raise SystemExit(f"Dataset has {len(df)} rows, fewer than the required {params['data']['min_rows']}.")
    return df


def build_manifest(params: dict) -> dict:
    path = p(params["data"]["path"])
    raw = pd.read_csv(path)
    return {
        "created_utc": utc_now(),
        "files": [{
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "rows": int(len(raw)),
            "columns": list(raw.columns),
        }],
    }


def verify_manifest(params: dict) -> list[str]:
    """Return a list of problems (empty = data matches the committed manifest)."""
    import json
    mpath = p(params["data"]["manifest"])
    if not mpath.exists():
        return [f"manifest {mpath} missing - run python -m mlops.data"]
    problems = []
    for f in json.loads(mpath.read_text(encoding="utf-8"))["files"]:
        actual = sha256_file(ROOT / f["path"])
        if actual != f["sha256"]:
            problems.append(f"{f['path']}: sha256 {actual[:12]}... != manifest {f['sha256'][:12]}...")
    return problems


def data_hash(params: dict) -> str:
    return sha256_file(p(params["data"]["path"]))


def cluster_groups(df: pd.DataFrame, params: dict) -> np.ndarray:
    """Group id per row: crop x k-means cluster (on standardised features, fitted per crop)."""
    feats, target = params["data"]["features"], params["data"]["target"]
    k = params["data"]["split"]["clusters_per_crop"]
    groups = np.empty(len(df), dtype=object)
    for crop, idx in df.groupby(target).groups.items():
        X = StandardScaler().fit_transform(df.loc[idx, feats].to_numpy(float))
        lab = KMeans(n_clusters=k, n_init=10, random_state=params["seed"]).fit_predict(X)
        groups[df.index.get_indexer(idx)] = [f"{crop}#{c}" for c in lab]
    return groups


def split(df: pd.DataFrame, params: dict):
    """Cluster-disjoint split. Returns (train_df, test_df, train_groups).

    For every crop, `test_clusters_per_crop` of its clusters (chosen with the seed) go to the test set.
    No cluster is ever in both sets, so test rows lie in regions of feature space the model did not see
    for that crop. A random split would put near-neighbours of every test row into training and mostly
    measure memorisation on this very clean dataset."""
    target = params["data"]["target"]
    groups = cluster_groups(df, params)
    rng = np.random.default_rng(params["seed"])
    test_groups = set()
    for crop in sorted(df[target].unique()):
        crop_groups = sorted({g for g in groups if g.split("#")[0] == crop})
        chosen = rng.choice(crop_groups, size=params["data"]["split"]["test_clusters_per_crop"], replace=False)
        test_groups.update(chosen)
    is_test = np.array([g in test_groups for g in groups])
    return df[~is_test].copy(), df[is_test].copy(), groups[~is_test], groups[is_test]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    params = load_params()
    if args.verify:
        problems = verify_manifest(params)
        for msg in problems:
            print("DATA MISMATCH:", msg)
        print("data manifest OK" if not problems else "data manifest FAILED")
        return 1 if problems else 0
    df = load(params)
    q = quality_report(df)
    manifest = build_manifest(params)
    manifest["quality"] = {"rows": q.n_rows, "classes": q.n_classes, "missing": q.missing_values,
                           "exact_duplicates": q.exact_duplicate_rows, "class_balance_ratio": q.class_balance_ratio,
                           "near_duplicates_0.05std": q.near_duplicate_pairs}
    write_json(p(params["data"]["manifest"]), manifest)
    tr, te, gtr, gte = split(df, params)
    print(f"rows={len(df)} classes={q.n_classes} sha256={manifest['files'][0]['sha256']}")
    print(f"split: train={len(tr)} test={len(te)} ({len(te)/len(df):.1%}), "
          f"shared clusters={len(set(gtr) & set(gte))}, test crops={te[params['data']['target']].nunique()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
