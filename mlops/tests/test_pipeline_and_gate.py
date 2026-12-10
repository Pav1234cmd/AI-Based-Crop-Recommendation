"""Tests for multi-family MLflow training, quality gate enforcement, and champion artifacts."""
from __future__ import annotations

import json

import joblib
import pandas as pd
import yaml

from mlops.pipeline.common import load_params, resolve_path
from mlops.pipeline.train_and_gate import check_quality_gate, run_train_and_gate


def test_multi_family_comparison_and_champion_artifacts():
    cfg = load_params()
    reports_dir = resolve_path(cfg["registry"]["reports_dir"])
    comp_df = pd.read_csv(reports_dir / "model_comparison.csv")
    assert comp_df["family"].nunique() >= 3
    assert len(comp_df) >= 5

    gate_report = json.loads((reports_dir / "quality_gate_report.json").read_text(encoding="utf-8"))
    assert gate_report["gate_passed"] is True
    assert gate_report["failures"] == []

    card = json.loads(resolve_path(cfg["registry"]["model_card_path"]).read_text(encoding="utf-8"))
    assert card["quality_gate_passed"] is True
    assert card["run_id"]
    assert card["data_sha256"]
    assert card["git_commit"]

    bundle = joblib.load(resolve_path(cfg["registry"]["champion_model_path"]))
    assert len(bundle["classes"]) == 22


def test_quality_gate_fails_and_blocks_registration_on_strict_threshold(tmp_path):
    cfg = load_params()
    cfg["quality_gate"]["min_accuracy"] = 1.01  # impossible threshold to verify gate rejection
    strict_params = tmp_path / "strict_params.yaml"
    strict_params.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    ok, failures = check_quality_gate(
        {
            "accuracy": 0.99,
            "f1_macro": 0.99,
            "top3_accuracy": 1.0,
            "log_loss": 0.05,
            "min_per_class_recall": 0.9,
            "min_costly_class_recall": 0.9,
        },
        cfg["quality_gate"],
    )
    assert ok is False
    assert any("accuracy" in msg for msg in failures)

    # Verify full pipeline blocks registration and returns False when gate fails
    cfg["model_grid"]["candidates"] = [cfg["model_grid"]["candidates"][0]]
    cfg["registry"]["reports_dir"] = str(tmp_path / "reports")
    cfg["registry"]["champion_model_path"] = str(tmp_path / "blocked.joblib")
    cfg["registry"]["model_card_path"] = str(tmp_path / "blocked_card.json")
    cfg["registry"]["tracking_uri"] = f"sqlite:///{(tmp_path / 'test_mlflow.db').as_posix()}"
    strict_params.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    passed, report = run_train_and_gate(params_path=strict_params, register_model=True)
    assert passed is False
    assert report["gate_passed"] is False
    assert not (tmp_path / "blocked.joblib").exists()
    assert not (tmp_path / "blocked_card.json").exists()
