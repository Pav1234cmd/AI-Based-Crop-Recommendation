"""Tests for SHA-256 data manifest, micro-cluster disjoint split, and statistical EDA."""
from __future__ import annotations

import json

import pandas as pd

from mlops.pipeline.common import load_params, resolve_path, sha256_file


def test_data_manifest_matches_raw_csv():
    cfg = load_params()
    raw_path = resolve_path(cfg["data"]["raw_path"])
    manifest_path = resolve_path(cfg["data"]["manifest_path"])
    assert manifest_path.exists(), "Run mlops.pipeline.run_pipeline first."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["primary_dataset_sha256"] == sha256_file(raw_path)
    assert manifest["quality_report"]["n_rows"] >= 1000
    assert manifest["quality_report"]["missing_values"] == 0


def test_cluster_disjoint_split_has_zero_group_overlap():
    cfg = load_params()
    proc_dir = resolve_path(cfg["data"]["processed_dir"])
    train_df = pd.read_csv(proc_dir / "train.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")
    split_summary = json.loads((proc_dir / "split_summary.json").read_text(encoding="utf-8"))

    assert split_summary["group_overlap"] == 0
    assert len(set(train_df["cluster_group"]) & set(test_df["cluster_group"])) == 0
    assert train_df["label"].nunique() == 22
    assert test_df["label"].nunique() == 22
    assert split_summary["test_to_train_nn_std_min"] > 0.1


def test_eda_summary_and_plots_exist():
    cfg = load_params()
    eda_dir = resolve_path(cfg["eda"]["output_dir"])
    summary = json.loads((eda_dir / "eda_summary.json").read_text(encoding="utf-8"))
    assert summary["scale_std_ratio_max_over_min"] > 10.0
    assert all(row["significant"] for row in summary["anova"])
    for plot_file in ("anova_f_stats.png", "correlation_heatmap.png", "pca_projection.png", "feature_importance.png"):
        assert (eda_dir / plot_file).exists()
