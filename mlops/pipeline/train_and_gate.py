"""Cross-validate candidates with MLflow tracking, enforce quality gate, and register @champion."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from .common import get_git_commit, load_params, resolve_path
from .models import build_candidate


def evaluate_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
    costly_classes: list[str],
) -> dict[str, Any]:
    """Compute overall, top-3, log-loss, and per-class recall metrics."""
    y_pred = classes[np.argmax(proba, axis=1)]
    acc = float(accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average="macro"))
    top3 = float(top_k_accuracy_score(y_true, proba, k=min(3, len(classes)), labels=classes))
    ll = float(log_loss(y_true, proba, labels=classes))
    recalls = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    per_class = {str(c): float(r) for c, r in zip(classes, recalls)}
    min_recall = float(min(per_class.values()))
    costly_recalls = [per_class[c] for c in costly_classes if c in per_class]
    min_costly_recall = float(min(costly_recalls)) if costly_recalls else min_recall
    return {
        "accuracy": acc,
        "f1_macro": f1_mac,
        "top3_accuracy": top3,
        "log_loss": ll,
        "min_per_class_recall": min_recall,
        "min_costly_class_recall": min_costly_recall,
        "per_class_recall": per_class,
    }


def check_quality_gate(metrics: dict[str, Any], gate_cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify held-out test metrics against explicit quality_gate thresholds."""
    failures: list[str] = []
    checks = [
        ("accuracy", ">=", float(gate_cfg["min_accuracy"])),
        ("f1_macro", ">=", float(gate_cfg["min_f1_macro"])),
        ("top3_accuracy", ">=", float(gate_cfg["min_top3_accuracy"])),
        ("log_loss", "<=", float(gate_cfg["max_log_loss"])),
        ("min_per_class_recall", ">=", float(gate_cfg["min_per_class_recall"])),
        ("min_costly_class_recall", ">=", float(gate_cfg["min_costly_class_recall"])),
    ]
    for metric_name, op, threshold in checks:
        val = float(metrics[metric_name])
        passed = val >= threshold if op == ">=" else val <= threshold
        if not passed:
            failures.append(f"{metric_name}={val:.4f} failed {op} {threshold:.4f}")
    return len(failures) == 0, failures


def save_comparison_plot(rows: list[dict[str, Any]], out_path: Path) -> None:
    df = pd.DataFrame(rows).sort_values("cv_f1_macro_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y_pos = np.arange(len(df))
    ax.barh(y_pos - 0.18, df["cv_f1_macro_mean"], height=0.34, color="#2e7d32", label="CV Macro-F1 (Group-disjoint)")
    ax.barh(y_pos + 0.18, df["test_accuracy"], height=0.34, color="#81c784", label="Held-out Test Accuracy")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["candidate"])
    ax.set_xlim(0.75, 1.01)
    ax.set_xlabel("Score")
    ax.set_title("Candidate Model Comparison Across 5 Algorithm Families")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_cm_plot(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=55, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("True Crop")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_train_and_gate(
    params_path: Path | str | None = None,
    register_model: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Train all candidate models in MLflow, select best by CV, enforce quality gate, register @champion."""
    cfg = load_params(params_path)
    seed = int(cfg["seed"])
    dcfg = cfg["data"]
    rcfg = cfg["registry"]
    gcfg = cfg["quality_gate"]
    features = list(dcfg["features"])
    target = str(dcfg["target"])
    costly_classes = list(gcfg.get("costly_classes") or [])

    processed_dir = resolve_path(dcfg["processed_dir"])
    manifest_path = resolve_path(dcfg["manifest_path"])
    reports_dir = resolve_path(rcfg["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_sha256 = manifest["primary_dataset_sha256"]
    git_commit = get_git_commit()

    X_train = train_df[features].to_numpy(dtype=float)
    y_train = train_df[target].to_numpy()
    groups_train = train_df["cluster_group"].to_numpy()
    X_test = test_df[features].to_numpy(dtype=float)
    y_test = test_df[target].to_numpy()

    tracking_uri = str(rcfg["tracking_uri"])
    if tracking_uri.startswith("sqlite:///") and not Path(tracking_uri.replace("sqlite:///", "")).is_absolute():
        rel_db = tracking_uri.replace("sqlite:///", "")
        abs_db = resolve_path(rel_db)
        abs_db.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{abs_db.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(str(rcfg["experiment_name"]))

    cv_folds = int(cfg["model_grid"]["cv_folds"])
    sgkf = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    comparison_rows: list[dict[str, Any]] = []
    candidate_records: dict[str, dict[str, Any]] = {}

    for cand in cfg["model_grid"]["candidates"]:
        cname = str(cand["name"])
        family = str(cand["family"])
        est = build_candidate(cand, seed=seed)

        with mlflow.start_run(run_name=cname) as run:
            mlflow.set_tags({
                "candidate": cname,
                "algorithm_family": family,
                "git_commit": git_commit,
                "data_sha256": data_sha256,
                "split_strategy": str(dcfg["split"]["strategy"]),
            })
            mlflow.log_params({
                "seed": seed,
                "family": family,
                "use_scaler": bool(cand.get("use_scaler", False)),
                "cv_folds": cv_folds,
                "data_sha256": data_sha256[:16],
                **{f"hp_{k}": str(v) for k, v in (cand.get("params") or {}).items()},
            })

            t0 = time.perf_counter()
            fold_acc, fold_f1, fold_top3, fold_ll = [], [], [], []
            for tr_i, va_i in sgkf.split(X_train, y_train, groups_train):
                m = clone(est).fit(X_train[tr_i], y_train[tr_i])
                proba = m.predict_proba(X_train[va_i])
                fm = evaluate_metrics(y_train[va_i], proba, m.classes_, costly_classes)
                fold_acc.append(fm["accuracy"])
                fold_f1.append(fm["f1_macro"])
                fold_top3.append(fm["top3_accuracy"])
                fold_ll.append(fm["log_loss"])

            fitted = clone(est).fit(X_train, y_train)
            train_sec = round(time.perf_counter() - t0, 3)
            test_proba = fitted.predict_proba(X_test)
            test_m = evaluate_metrics(y_test, test_proba, fitted.classes_, costly_classes)

            cv_summary = {
                "cv_accuracy_mean": float(np.mean(fold_acc)),
                "cv_accuracy_std": float(np.std(fold_acc)),
                "cv_f1_macro_mean": float(np.mean(fold_f1)),
                "cv_f1_macro_std": float(np.std(fold_f1)),
                "cv_top3_accuracy_mean": float(np.mean(fold_top3)),
                "cv_log_loss_mean": float(np.mean(fold_ll)),
                "train_seconds": train_sec,
            }
            mlflow.log_metrics({
                **cv_summary,
                "test_accuracy": test_m["accuracy"],
                "test_f1_macro": test_m["f1_macro"],
                "test_top3_accuracy": test_m["top3_accuracy"],
                "test_log_loss": test_m["log_loss"],
                "test_min_per_class_recall": test_m["min_per_class_recall"],
                "test_min_costly_class_recall": test_m["min_costly_class_recall"],
            })

            cm_path = reports_dir / f"cm_{cname}.png"
            y_pred_test = fitted.classes_[np.argmax(test_proba, axis=1)]
            save_cm_plot(y_test, y_pred_test, fitted.classes_, f"Held-out Confusion Matrix - {cname}", cm_path)
            mlflow.log_artifact(str(cm_path), artifact_path="plots")

            mlflow.sklearn.log_model(fitted, name="model", serialization_format="cloudpickle")

            row = {
                "candidate": cname,
                "family": family,
                "run_id": run.info.run_id,
                **cv_summary,
                "test_accuracy": test_m["accuracy"],
                "test_f1_macro": test_m["f1_macro"],
                "test_top3_accuracy": test_m["top3_accuracy"],
                "test_log_loss": test_m["log_loss"],
                "test_min_per_class_recall": test_m["min_per_class_recall"],
                "test_min_costly_class_recall": test_m["min_costly_class_recall"],
            }
            comparison_rows.append(row)
            candidate_records[cname] = {
                "estimator": fitted,
                "row": row,
                "test_metrics": test_m,
                "run_id": run.info.run_id,
            }

    comp_df = pd.DataFrame(comparison_rows).sort_values(
        by=["cv_f1_macro_mean", "cv_top3_accuracy_mean", "cv_log_loss_mean"],
        ascending=[False, False, True],
    )
    comp_csv = reports_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)
    comp_plot = reports_dir / "model_comparison.png"
    save_comparison_plot(comparison_rows, comp_plot)

    winner_name = str(comp_df.iloc[0]["candidate"])
    winner = candidate_records[winner_name]
    gate_passed, gate_failures = check_quality_gate(winner["test_metrics"], gcfg)

    gate_report = {
        "winner_candidate": winner_name,
        "winner_family": winner["row"]["family"],
        "winner_run_id": winner["run_id"],
        "gate_passed": gate_passed,
        "failures": gate_failures,
        "thresholds": gcfg,
        "held_out_metrics": winner["test_metrics"],
        "git_commit": git_commit,
        "data_sha256": data_sha256,
        "evaluated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (reports_dir / "quality_gate_report.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")

    # Log comparison + EDA + gate status onto winner run
    eda_dir = resolve_path(cfg["eda"]["output_dir"])
    with mlflow.start_run(run_id=winner["run_id"]):
        mlflow.log_metric("quality_gate_passed", 1.0 if gate_passed else 0.0)
        mlflow.log_artifact(str(comp_csv), artifact_path="reports")
        mlflow.log_artifact(str(comp_plot), artifact_path="plots")
        mlflow.log_artifact(str(reports_dir / "quality_gate_report.json"), artifact_path="reports")
        if eda_dir.exists():
            for png in sorted(eda_dir.glob("*.png")):
                mlflow.log_artifact(str(png), artifact_path="eda_plots")

    if not gate_passed:
        return False, gate_report

    # Register winning model in MLflow Model Registry and assign @champion alias
    model_version = "unregistered"
    if register_model:
        reg_name = str(rcfg["registered_model_name"])
        alias = str(rcfg["champion_alias"])
        model_uri = f"runs:/{winner['run_id']}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=reg_name)
        client = MlflowClient(tracking_uri=tracking_uri)
        client.set_registered_model_alias(name=reg_name, alias=alias, version=mv.version)
        model_version = str(mv.version)

    champion_path = resolve_path(rcfg["champion_model_path"])
    champion_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": winner["estimator"],
        "classes": [str(c) for c in winner["estimator"].classes_],
        "features": features,
        "candidate_name": winner_name,
        "algorithm_family": winner["row"]["family"],
        "run_id": winner["run_id"],
        "model_version": model_version,
        "alias": str(rcfg["champion_alias"]),
        "registered_model_name": str(rcfg["registered_model_name"]),
        "git_commit": git_commit,
        "data_sha256": data_sha256,
    }
    joblib.dump(bundle, champion_path)

    model_card = {
        "registered_model_name": str(rcfg["registered_model_name"]),
        "alias": str(rcfg["champion_alias"]),
        "version": model_version,
        "run_id": winner["run_id"],
        "candidate_name": winner_name,
        "algorithm_family": winner["row"]["family"],
        "git_commit": git_commit,
        "data_sha256": data_sha256,
        "split_strategy": str(dcfg["split"]["strategy"]),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "features": features,
        "classes": [str(c) for c in winner["estimator"].classes_],
        "cv_metrics": {
            "accuracy_mean": winner["row"]["cv_accuracy_mean"],
            "f1_macro_mean": winner["row"]["cv_f1_macro_mean"],
            "top3_accuracy_mean": winner["row"]["cv_top3_accuracy_mean"],
            "log_loss_mean": winner["row"]["cv_log_loss_mean"],
        },
        "held_out_metrics": {
            "accuracy": winner["test_metrics"]["accuracy"],
            "f1_macro": winner["test_metrics"]["f1_macro"],
            "top3_accuracy": winner["test_metrics"]["top3_accuracy"],
            "log_loss": winner["test_metrics"]["log_loss"],
            "min_per_class_recall": winner["test_metrics"]["min_per_class_recall"],
            "min_costly_class_recall": winner["test_metrics"]["min_costly_class_recall"],
        },
        "quality_gate_passed": True,
        "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    card_path = resolve_path(rcfg["model_card_path"])
    card_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    return True, gate_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train models with MLflow and enforce quality gate.")
    parser.add_argument("--params", type=str, default=None, help="Optional path to params.yaml override.")
    parser.add_argument("--no-register", action="store_true", help="Skip MLflow registry registration.")
    args = parser.parse_args()

    passed, report = run_train_and_gate(params_path=args.params, register_model=not args.no_register)
    print(json.dumps(report, indent=2))
    if not passed:
        print("QUALITY GATE FAILED: model was NOT registered.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
