"""Phase 2-4 - reproducible, leak-free training script.

    python -m src.train_models [--include-optional] [--skip-shap]

Pipeline (no step ever sees test data):
  1  load + validate schema                     7  train every model on full training split
  2  missing / duplicate / near-duplicate check 8  evaluate every model ONCE on the untouched test split
  3  stratified train/test split                9  select winner using TRAINING-split CV only
  4  class-distribution check                  10  compare sigmoid vs isotonic calibration (training CV)
  5  models wrapped in Pipelines (scaling      11  fit calibrated model, report log loss / Brier / ECE
     only where an algorithm needs it)         12  save model, metadata, reports
  6  stratified K-fold CV on training split
"""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

from . import config as C
from .calibration import calibration_metrics, compare_calibration, make_calibrated
from .data_preprocessing import (clean_dataset, cross_split_overlap, load_dataset,
                                 quality_report, split_data, test_to_train_near_duplicate_share)
from .evaluate_models import (comparison_dataframe, evaluate_predictions, save_confusion_matrix,
                              save_reliability_plot, top_k_accuracy, write_json)

DATASET_PROVENANCE = ("Development dataset: repository-provided copy of the Crop Recommendation dataset "
                      "(not verified to be identical to the official Kaggle release).")


# ------------------------------------------------------------------------- model registry
def get_model_registry(include_optional: bool = False) -> dict:
    """name -> unfitted estimator. Hyper-parameters are library defaults / common settings and were
    NOT tuned (tuning would have to be nested inside CV; listed under future work)."""
    from xgboost import XGBClassifier
    s = C.RANDOM_STATE
    reg = {
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=s, n_jobs=1),
        "xgboost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist",
                                 eval_metric="mlogloss", random_state=s, n_jobs=1, verbosity=0),
        "decision_tree": DecisionTreeClassifier(random_state=s),
        # SVM and k-distance methods need scaled inputs; the scaler lives INSIDE the pipeline so it is
        # fitted on each training fold only.
        "svm": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=s))]),
        "naive_bayes": GaussianNB(),
    }
    if include_optional:
        try:
            from lightgbm import LGBMClassifier
            reg["lightgbm"] = LGBMClassifier(n_estimators=200, random_state=s, n_jobs=1, verbose=-1)
        except ImportError:
            print("[info] lightgbm not installed - skipped (optional).")
        try:
            from catboost import CatBoostClassifier
            reg["catboost"] = CatBoostClassifier(iterations=200, random_seed=s, verbose=0, thread_count=1)
        except ImportError:
            print("[info] catboost not installed - skipped (optional).")
    return reg


# ------------------------------------------------------------------------ cross-validation
def cross_validate_model(estimator, X: np.ndarray, y: np.ndarray, folds: int = C.CV_FOLDS) -> dict:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=C.RANDOM_STATE)
    per = {"accuracy": [], "f1_macro": [], "top3_accuracy": [], "log_loss": []}
    n_classes = len(np.unique(y))
    t0 = time.time()
    for tr, va in skf.split(X, y):
        model = clone(estimator).fit(X[tr], y[tr])
        proba = model.predict_proba(X[va])
        m = evaluate_predictions(y[va], proba)
        per["accuracy"].append(m["accuracy"]); per["f1_macro"].append(m["f1_macro"])
        per["top3_accuracy"].append(m["top3_accuracy"])
        per["log_loss"].append(float(log_loss(y[va], proba, labels=list(range(n_classes)))))
    out = {"folds": folds, "seconds": round(time.time() - t0, 1)}
    for k, v in per.items():
        out[f"{k}_mean"], out[f"{k}_std"], out[f"{k}_folds"] = float(np.mean(v)), float(np.std(v)), v
    return out


def selection_key(cv: dict):
    """Rule (documented in README): highest CV macro-F1; ties -> higher CV top-3; then lower CV log loss."""
    return (-round(cv["f1_macro_mean"], 10), -round(cv["top3_accuracy_mean"], 10), cv["log_loss_mean"])


# ---------------------------------------------------------------------------------- helpers
def _sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _profiles(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Per-crop feature quartiles computed from the TRAINING split only (used by the organic module
    to say whether an input is below / within / above what the dataset typically shows for a crop)."""
    out = {}
    for crop, g in X_train.groupby(y_train):
        out[str(crop)] = {f: {"p25": float(g[f].quantile(.25)), "p50": float(g[f].quantile(.5)),
                              "p75": float(g[f].quantile(.75))} for f in C.FEATURES}
    return out


# ----------------------------------------------------------------------------------- one variant
def train_variant(name: str, features: list[str], X_train, X_test, y_train, y_test, le, args, profiles: dict, shared_meta: dict) -> dict:
    """Train + select + calibrate + save ONE variant (an input subset) with the identical leak-free procedure.
    All variants share the same train/test rows. Returns the metadata dict."""
    model_path, meta_path, rep_dir = C.variant_paths(name)
    is_main = name == "full"
    metrics_dir = C.METRICS_DIR if is_main else rep_dir / "metrics"
    calib_dir = C.CALIB_DIR if is_main else rep_dir / "calibration"
    for d in (metrics_dir, calib_dir):
        d.mkdir(parents=True, exist_ok=True)
    print(f"\n===== variant '{name}': features = {features}")

    class_names = list(le.classes_)
    ytr, yte = le.transform(y_train), le.transform(y_test)
    Xtr, Xte = X_train[features].to_numpy(float), X_test[features].to_numpy(float)

    registry = get_model_registry(args.include_optional)
    cv_results, test_results, fitted = {}, {}, {}
    for mname, est in registry.items():
        print(f"[cv] {mname} ...", flush=True)
        cv_results[mname] = cross_validate_model(est, Xtr, ytr)
        model = clone(est).fit(Xtr, ytr)
        proba = model.predict_proba(Xte)
        test_results[mname] = evaluate_predictions(yte, proba)
        fitted[mname] = model
        if is_main:
            save_confusion_matrix(yte, proba.argmax(1), class_names, C.CM_DIR / f"{mname}.png", f"Test confusion matrix - {mname}")
        print(f"     CV acc={cv_results[mname]['accuracy_mean']:.4f} F1={cv_results[mname]['f1_macro_mean']:.4f} "
              f"| test acc={test_results[mname]['accuracy']:.4f} top3={test_results[mname]['top3_accuracy']:.4f}")

    rule_winner = min(cv_results, key=lambda n: selection_key(cv_results[n]))
    if args.model_override and is_main:
        if args.model_override not in cv_results:
            raise SystemExit(f"--model-override must be one of {list(cv_results)}")
        selected, selection_mode = args.model_override, "manual_override"
        print(f"[select] MANUAL OVERRIDE -> {selected} (rule-based CV winner would be {rule_winner})")
    else:
        selected, selection_mode = rule_winner, "rule"
        print(f"[select] winner by training-split CV macro-F1: {selected}")

    print("[calibration] comparing sigmoid vs isotonic with CV on training split ...", flush=True)
    cal = compare_calibration(registry[selected], Xtr, ytr)
    method = cal["selected_method"]
    calibrated = make_calibrated(registry[selected], method).fit(Xtr, ytr)
    p_cal, p_base = calibrated.predict_proba(Xte), fitted[selected].predict_proba(Xte)
    test_cal = {
        "uncalibrated": {**evaluate_predictions(yte, p_base), **calibration_metrics(yte, p_base)},
        # ranking of the calibrated model: ties broken by the uncalibrated probabilities (see rank_classes)
        method: {**evaluate_predictions(yte, p_cal, tiebreak=p_base), **calibration_metrics(yte, p_cal)},
    }
    s_cal = -np.sort(-p_cal, axis=1)
    tie_stats = {"rows_with_zero_prob_at_rank2": int((s_cal[:, 1] == 0).sum()), "rows_with_zero_prob_at_rank3": int((s_cal[:, 2] == 0).sum()),
                 "rows_with_exact_tie_rank2_rank3": int((s_cal[:, 1] == s_cal[:, 2]).sum()), "n_test": len(yte)}
    peaked = {"share_test_rows_top_prob_above_0.99": float((p_cal.max(1) > 0.99).mean()),
              "median_top_prob": float(np.median(p_cal.max(1))), "median_rank2_prob": float(np.median(s_cal[:, 1]))}
    agreement = float((p_cal.argmax(1) == p_base.argmax(1)).mean())
    save_reliability_plot({"Uncalibrated": (yte, p_base), f"Calibrated ({method})": (yte, p_cal)},
                          calib_dir / "reliability_test.png", f"Reliability diagram on test split - {selected} ({name})")
    write_json({"variant": name, "features": features, "selected_model": selected, "selected_method": method, "selection_rule": cal["selection_rule"],
                "training_cv": cal["cv_results"], "test_split": test_cal, "base_vs_calibrated_top1_agreement_on_test": agreement,
                "calibrated_tail_ties_on_test": tie_stats, "calibrated_probability_peakedness_on_test": peaked}, calib_dir / "calibration_metrics.json")
    print(f"[calibration] selected={method} | test log loss {test_cal['uncalibrated']['log_loss']:.4f} -> {test_cal[method]['log_loss']:.4f}")

    cmp_df = comparison_dataframe(cv_results, test_results, selected)
    cmp_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    (metrics_dir / "model_comparison.md").write_text(cmp_df.to_markdown(index=False) if _has_tabulate() else cmp_df.to_string(index=False), encoding="utf-8")
    write_json(cv_results, metrics_dir / "cv_results.json")
    write_json(test_results, metrics_dir / "test_results.json")

    background = X_train.sample(n=min(100, len(X_train)), random_state=C.RANDOM_STATE)[features].to_numpy(float)
    bundle = {"calibrated_model": calibrated, "base_model": fitted[selected], "classes": class_names, "features": list(features),
              "model_name": selected, "calibration_method": method, "shap_background": background, "variant": name}
    joblib.dump(bundle, model_path, compress=3)
    metadata = {
        **shared_meta, "variant": name, "features": list(features), "classes": class_names,
        "selected_model": selected, "selection_mode": selection_mode, "rule_based_cv_winner": rule_winner,
        "selection_rule": "highest mean CV macro-F1 on training split; ties -> CV top-3, then CV log loss",
        "calibration": {"selected_method": method, "selection_rule": cal["selection_rule"], "inner_cv": 3},
        "cv_results": {k: {m: v for m, v in d.items() if not m.endswith("_folds")} for k, d in cv_results.items()},
        "test_results": test_results, "test_results_selected_calibrated": test_cal,
        "training_ranges": {f: {"min": float(X_train[f].min()), "max": float(X_train[f].max())} for f in C.FEATURES},
        "crop_feature_profiles_training_split": profiles,
        "shap_report": "not generated" if args.skip_shap else "pending",
    }
    write_json(metadata, meta_path)
    print(f"[save] {model_path.name}, {meta_path.name}")
    if not args.skip_shap:
        try:
            from .explainability import generate_global_report
            generate_global_report(bundle, X_test, out_dir=(C.SHAP_DIR if is_main else rep_dir / "shap"))
            metadata["shap_report"] = "generated"
        except Exception as exc:  # do not discard a trained model, but say so loudly
            metadata["shap_report"] = f"FAILED: {exc!r}"
            print(f"[shap][ERROR] global report failed: {exc!r}", file=sys.stderr)
        write_json(metadata, meta_path)
    return metadata


# ------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DATA_PATH))
    ap.add_argument("--include-optional", action="store_true", help="also train LightGBM / CatBoost if installed")
    ap.add_argument("--skip-shap", action="store_true")
    ap.add_argument("--model-override", default=None,
                    help="MANUAL override of the CV-selected model for the FULL variant (e.g. random_forest). Recorded in metadata as a manual choice.")
    ap.add_argument("--provenance", default=None, help="Free-text description of where a custom --data file comes from (stored in the metadata).")
    ap.add_argument("--variants", default=",".join(C.VARIANTS), help="comma-separated subset of: " + ", ".join(C.VARIANTS))
    args = ap.parse_args(argv)
    t_start = time.time()
    wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in wanted if v not in C.VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}; choose from {list(C.VARIANTS)}")
    for d in (C.MODEL_DIR, C.METRICS_DIR, C.CM_DIR, C.CALIB_DIR, C.SHAP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1-4 ---- load, validate, inspect, split (ONCE, shared by every variant) -------------------
    raw = load_dataset(args.data)
    qr = quality_report(raw)
    df = clean_dataset(raw)
    print(f"[data] rows={qr.n_rows} classes={qr.n_classes} missing={qr.missing_values} "
          f"exact_dups={qr.exact_duplicate_rows} near_dup_rows(<{qr.near_duplicate_threshold_std} std, same label)={qr.near_duplicate_pairs} "
          f"balance(max/min)={qr.class_balance_ratio:.2f}")
    for w in qr.warnings:
        print("[data][warning]", w)
    X_train, X_test, y_train, y_test = split_data(df)
    overlap = cross_split_overlap(X_train, X_test)
    near_share = test_to_train_near_duplicate_share(X_train, X_test)
    assert overlap["shared_row_indices"] == 0 and overlap["identical_feature_rows_shared"] == 0, "LEAKAGE: train/test overlap"
    print(f"[split] train={len(X_train)} test={len(X_test)} overlap={overlap} test->train near-dup share={near_share:.3f}")
    pd.DataFrame({"row_index": X_train.index}).to_csv(C.METRICS_DIR / "train_row_indices.csv", index=False)
    pd.DataFrame({"row_index": X_test.index}).to_csv(C.METRICS_DIR / "test_row_indices.csv", index=False)
    write_json(qr.to_dict(), C.METRICS_DIR / "data_quality.json")

    le = LabelEncoder().fit(y_train)                       # label encoding fitted on TRAINING labels only
    shared_meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"path": _rel(args.data), "sha256": _sha256(args.data), "provenance": _provenance(args),
                    "rows_raw": qr.n_rows, "rows_after_cleaning": len(df), "n_classes": qr.n_classes},
        "split": {"test_size": C.TEST_SIZE, "random_state": C.RANDOM_STATE, "stratified": True, "n_train": len(X_train), "n_test": len(X_test),
                  "overlap_check": overlap, "test_to_train_near_duplicate_share_005std": near_share},
        "augmentation": "OFF (classes balanced; augmentation, if ever used, must run inside training folds only)",
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    try:
        import xgboost, shap  # noqa
        shared_meta["versions"].update({"xgboost": xgboost.__version__, "shap": shap.__version__})
    except Exception:
        pass
    profiles = _profiles(X_train, y_train)

    # 5-12 ---- every requested variant -----------------------------------------------------------
    summary = {}
    for name in wanted:
        md = train_variant(name, C.VARIANTS[name], X_train, X_test, y_train, y_test, le, args, profiles, shared_meta)
        sel = md["test_results_selected_calibrated"][md["calibration"]["selected_method"]]
        summary[name] = {"features": C.VARIANTS[name], "selected_model": md["selected_model"], "test_accuracy": sel["accuracy"], "test_top3_accuracy": sel["top3_accuracy"]}
    write_json(summary, C.METRICS_DIR / "variants_summary.json")
    print("\n[summary] calibrated test results per variant:")
    for k, v in summary.items():
        print(f"   {k:12s} {v['selected_model']:14s} top-1 {v['test_accuracy']:.4f}  top-3 {v['test_top3_accuracy']:.4f}  features={v['features']}")
    print(f"[done] {time.time() - t_start:.0f}s")


def _rel(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(C.PROJECT_ROOT))
    except ValueError:
        return p.name                                    # never store machine-specific absolute paths


def _provenance(args) -> str:
    if args.provenance:
        return args.provenance
    return DATASET_PROVENANCE if Path(args.data).resolve() == C.DATA_PATH.resolve() else "User-supplied dataset (provenance not stated)"


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
