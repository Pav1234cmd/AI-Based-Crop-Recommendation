"""Data ingestion, SHA-256 manifest, quality validation, and cluster-disjoint splitting."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import clean_dataset, load_dataset, quality_report

from .common import get_git_commit, load_params, resolve_path, sha256_file


def build_data_manifest(raw_path: Path, extra_files: list[Path] | None = None) -> dict[str, Any]:
    """Build a deterministic SHA-256 manifest for data files."""
    files = [raw_path] + (extra_files or [])
    entries = {}
    for fpath in files:
        if fpath.exists() and fpath.is_file():
            rel = str(fpath.relative_to(resolve_path("."))).replace("\\", "/")
            entries[rel] = {
                "sha256": sha256_file(fpath),
                "size_bytes": fpath.stat().st_size,
            }
    return {
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "primary_dataset_sha256": sha256_file(raw_path),
        "files": entries,
    }


def assign_microcluster_groups(
    X: pd.DataFrame,
    y: pd.Series,
    n_clusters_per_class: int,
    seed: int,
) -> np.ndarray:
    """Cluster each class in standardized feature space so near-neighbors stay together across splits."""
    Z = StandardScaler().fit_transform(X.to_numpy(dtype=float))
    groups = np.zeros(len(X), dtype=int)
    gid = 0
    y_arr = y.to_numpy()
    for crop in sorted(np.unique(y_arr)):
        idx = np.where(y_arr == crop)[0]
        k = min(n_clusters_per_class, len(idx))
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(Z[idx])
        groups[idx] = gid + labels
        gid += k
    return groups


def compute_baseline_stats(
    train_df: pd.DataFrame,
    features: list[str],
    target: str,
    psi_bins: int = 10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute training-split quantile bin edges for PSI drift monitoring and per-crop medians for fallback."""
    baseline: dict[str, Any] = {"features": {}, "psi_bins": psi_bins}
    for feat in features:
        vals = train_df[feat].to_numpy(dtype=float)
        quantiles = np.linspace(0.0, 1.0, psi_bins + 1)
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 3:
            edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-6, psi_bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(vals, bins=edges)
        props = np.clip(counts / max(len(vals), 1), 1e-6, None)
        props = props / props.sum()
        baseline["features"][feat] = {
            "min": float(vals.min()),
            "max": float(vals.max()),
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "bin_edges": [float(e) if np.isfinite(e) else ("-inf" if e < 0 else "inf") for e in edges],
            "expected_props": [float(p) for p in props],
        }

    priors: dict[str, Any] = {"features": features, "crops": {}}
    for crop, grp in train_df.groupby(target):
        priors["crops"][str(crop)] = {
            f: {
                "median": float(grp[f].median()),
                "iqr": float(max(grp[f].quantile(0.75) - grp[f].quantile(0.25), 1e-3)),
            }
            for f in features
        }
    return baseline, priors


def run_data_prep(params_path: Path | str | None = None) -> dict[str, Any]:
    """Execute data validation, manifest generation, and group-disjoint split."""
    cfg = load_params(params_path)
    seed = int(cfg["seed"])
    dcfg = cfg["data"]
    rcfg = cfg["registry"]
    mcfg = cfg["monitoring"]

    raw_path = resolve_path(dcfg["raw_path"])
    manifest_path = resolve_path(dcfg["manifest_path"])
    processed_dir = resolve_path(dcfg["processed_dir"])
    baseline_path = resolve_path(rcfg["baseline_stats_path"])
    priors_path = resolve_path(cfg["serving"]["fallback_priors_path"])

    for p in (manifest_path.parent, processed_dir, baseline_path.parent, priors_path.parent):
        p.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(raw_path)
    qr = quality_report(raw_df, near_dup_threshold_std=float(dcfg["split"]["near_dup_threshold_std"]))
    clean_df = clean_dataset(raw_df)

    extra_files = [
        resolve_path("config/ranking_weights.yaml"),
        resolve_path("config/garden_weights.yaml"),
    ]
    manifest = build_data_manifest(raw_path, extra_files=extra_files)
    manifest["quality_report"] = qr.to_dict()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    features = list(dcfg["features"])
    target = str(dcfg["target"])
    X = clean_df[features]
    y = clean_df[target]

    groups = assign_microcluster_groups(
        X,
        y,
        n_clusters_per_class=int(dcfg["split"]["n_micro_clusters_per_class"]),
        seed=seed,
    )
    sgkf = StratifiedGroupKFold(
        n_splits=int(dcfg["split"]["cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    splits = list(sgkf.split(X, y, groups))
    test_fold = int(dcfg["split"]["test_fold"])
    tr_idx, te_idx = splits[test_fold]

    train_df = clean_df.iloc[tr_idx].copy()
    test_df = clean_df.iloc[te_idx].copy()
    train_groups = groups[tr_idx]
    test_groups = groups[te_idx]

    # Disjointness & nearest-neighbor generalisation audit
    group_overlap = len(set(train_groups.tolist()) & set(test_groups.tolist()))
    idx_overlap = len(set(train_df.index.tolist()) & set(test_df.index.tolist()))
    if group_overlap != 0 or idx_overlap != 0:
        raise RuntimeError(f"Split leakage detected: group_overlap={group_overlap}, idx_overlap={idx_overlap}")

    scaler = StandardScaler().fit(train_df[features].to_numpy(dtype=float))
    nn = NearestNeighbors(n_neighbors=1).fit(scaler.transform(train_df[features].to_numpy(dtype=float)))
    dists, _ = nn.kneighbors(scaler.transform(test_df[features].to_numpy(dtype=float)))

    train_out = train_df.copy()
    train_out["cluster_group"] = train_groups
    test_out = test_df.copy()
    test_out["cluster_group"] = test_groups

    train_csv = processed_dir / "train.csv"
    test_csv = processed_dir / "test.csv"
    train_out.to_csv(train_csv, index=False)
    test_out.to_csv(test_csv, index=False)

    baseline, priors = compute_baseline_stats(
        train_df,
        features=features,
        target=target,
        psi_bins=int(mcfg["psi_bins"]),
    )
    baseline["data_sha256"] = manifest["primary_dataset_sha256"]
    baseline_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    priors_path.write_text(json.dumps(priors, indent=2), encoding="utf-8")

    summary = {
        "strategy": dcfg["split"]["strategy"],
        "reason": (
            "Per-crop standardized KMeans micro-clusters (k=5 per crop, 110 total groups) are kept intact "
            "via StratifiedGroupKFold so entire local soil-climate sub-regimes are held out in test, "
            "preventing nearest-neighbor memorisation."
        ),
        "n_total": int(len(clean_df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_classes_train": int(train_df[target].nunique()),
        "n_classes_test": int(test_df[target].nunique()),
        "group_overlap": int(group_overlap),
        "row_index_overlap": int(idx_overlap),
        "test_to_train_nn_std_min": float(dists.min()),
        "test_to_train_nn_std_mean": float(dists.mean()),
        "test_to_train_nn_std_p10": float(np.percentile(dists, 10)),
        "data_sha256": manifest["primary_dataset_sha256"],
    }
    (processed_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_data_prep()
    print(json.dumps(result, indent=2))
