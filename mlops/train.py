"""Training stage with MLflow tracking, a quality gate and the MLflow Model Registry.

    python -m mlops.train            # exit 0 = gate passed and model registered as @champion; exit 1 = gate failed

Steps: verify data manifest -> cluster-disjoint split -> grouped CV of every candidate in params.yaml (one nested
MLflow run each) -> pick the best by training-CV macro-F1 -> refit on the training split -> ONE evaluation on the
held-out clusters -> quality gate -> (only if passed) log + register model, set alias, export for the API.
"""
from __future__ import annotations

import itertools
import json
import platform
import sys
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, recall_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import data as D
from .common import ROOT, git_commit, git_dirty, load_params, p, utc_now, write_json
from .features import make_pipeline, skewed_columns

warnings.filterwarnings("ignore", category=UserWarning)
FAMILY = {"logreg": "linear", "svm": "kernel", "knn": "instance-based", "naive_bayes": "probabilistic",
          "random_forest": "tree ensemble (bagging)", "xgboost": "tree ensemble (boosting)"}


# ------------------------------------------------------------------------------------------- candidates
def make_estimator(algo: str, hp: dict, seed: int):
    if algo == "logreg":
        return LogisticRegression(C=hp["C"], max_iter=5000)
    if algo == "svm":
        return SVC(C=hp["C"], kernel="rbf", probability=True, random_state=seed)
    if algo == "knn":
        return KNeighborsClassifier(n_neighbors=hp["n_neighbors"], weights="distance")
    if algo == "naive_bayes":
        return GaussianNB(var_smoothing=hp["var_smoothing"])
    if algo == "random_forest":
        return RandomForestClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], random_state=seed, n_jobs=-1)
    if algo == "xgboost":
        return XGBClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], learning_rate=0.1,
                             tree_method="hist", eval_metric="mlogloss", random_state=seed, n_jobs=4, verbosity=0)
    raise ValueError(algo)


def candidates(params: dict):
    for algo, grid in params["models"].items():
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            yield algo, dict(zip(keys, values, strict=False))


def cand_name(algo: str, hp: dict) -> str:
    return algo + "[" + ",".join(f"{k}={v}" for k, v in hp.items()) + "]"


# ------------------------------------------------------------------------------------------- metrics
def water_classes(params: dict) -> dict:
    crops = json.loads(p(params["water_classes_file"]).read_text(encoding="utf-8"))["crops"]
    return {c: v["water_requirement"] for c, v in crops.items()}


def evaluate(y_true: np.ndarray, proba: np.ndarray, classes: list[str], water: dict) -> dict:
    """y_true are encoded ints; classes maps int -> crop name."""
    labels = list(range(len(classes)))
    pred = proba.argmax(axis=1)
    rec = recall_score(y_true, pred, labels=labels, average=None, zero_division=0)
    present = np.isin(labels, y_true)
    rec_present = {classes[i]: float(r) for i, r in enumerate(rec) if present[i]}
    worst = min(rec_present, key=rec_present.get)
    low = np.array([water[classes[t]] == "low" for t in y_true])
    costly = np.array([water[classes[t]] == "low" and water[classes[q]] == "high" for t, q in zip(y_true, pred, strict=False)])
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, labels=sorted(set(y_true)), average="macro")),
        "top3_accuracy": float(top_k_accuracy_score(y_true, proba, k=3, labels=labels)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-15, 1), labels=labels)),
        "min_class_recall": rec_present[worst],
        "worst_class": worst,
        "costly_error_rate": float(costly.sum() / max(low.sum(), 1)),
        "costly_errors": int(costly.sum()),
        "low_water_rows": int(low.sum()),
        "per_class_recall": rec_present,
    }


def cross_validate(pipe, X, y, groups, folds: int, seed: int, classes, water) -> dict:
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    per = {k: [] for k in ("accuracy", "f1_macro", "top3_accuracy", "log_loss", "min_class_recall")}
    for tr, va in cv.split(X, y, groups):
        m = clone(pipe).fit(X.iloc[tr], y[tr])
        res = evaluate(y[va], m.predict_proba(X.iloc[va]), classes, water)
        for k in per:
            per[k].append(res[k])
    return {f"cv_{k}": float(np.mean(v)) for k, v in per.items()} | {f"cv_{k}_std": float(np.std(v)) for k, v in per.items()}


def gate_check(metrics: dict, gate: dict) -> dict:
    checks = {
        "top3_accuracy": (metrics["top3_accuracy"], ">=", gate["top3_accuracy"]),
        "f1_macro": (metrics["f1_macro"], ">=", gate["f1_macro"]),
        "min_class_recall": (metrics["min_class_recall"], ">=", gate["min_class_recall"]),
        "costly_error_rate": (metrics["costly_error_rate"], "<=", gate["costly_error_rate_max"]),
    }
    out = {}
    for k, (v, op, thr) in checks.items():
        ok = v >= thr if op == ">=" else v <= thr
        out[k] = {"value": round(v, 4), "op": op, "threshold": thr, "passed": bool(ok)}
    return {"passed": all(c["passed"] for c in out.values()), "checks": out}


# ------------------------------------------------------------------------------------------- reference data
def reference_stats(X_train: pd.DataFrame, y_train_names: pd.Series, bins: int) -> dict:
    """Saved with the model: decile edges for PSI drift monitoring and per-crop medians for the safe fallback."""
    from .monitor import bin_fractions
    ref = {"features": list(X_train.columns), "psi_edges": {}, "psi_expected": {}, "train_std": {}, "class_medians": {}}
    for f in X_train.columns:
        edges = np.unique(np.quantile(X_train[f], np.linspace(0, 1, bins + 1)))
        ref["psi_edges"][f] = [float(e) for e in edges]
        ref["psi_expected"][f] = bin_fractions(X_train[f].to_numpy(float), ref["psi_edges"][f])
        ref["train_std"][f] = float(X_train[f].std())
    for crop, g in X_train.groupby(y_train_names):
        ref["class_medians"][str(crop)] = {f: float(g[f].median()) for f in X_train.columns}
    ref["training_ranges"] = {f: [float(X_train[f].min()), float(X_train[f].max())] for f in X_train.columns}
    return ref


# ------------------------------------------------------------------------------------------- plots
def plot_cv(rows: list[dict], path):
    df = pd.DataFrame(rows).sort_values("cv_f1_macro")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["candidate"], df["cv_f1_macro"], xerr=df["cv_f1_macro_std"], color="#2a6f97", capsize=3)
    lo = max(0.0, df["cv_f1_macro"].min() - 3 * df["cv_f1_macro_std"].max() - 0.02)
    ax.set_xlim(lo, 1.0); ax.set_xlabel("grouped 5-fold CV macro-F1 (mean ± std)")
    ax.set_title("Candidate models (training split, cluster-grouped CV)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(y_true, pred, classes, path):
    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, classes, rotation=90, fontsize=7); ax.set_yticks(labels, classes, fontsize=7)
    for i in labels:
        for j in labels:
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Champion on held-out clusters (test split)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_recall(per_class: dict, threshold: float, path):
    s = pd.Series(per_class).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(s.index, s.values, color=["#d1495b" if v < threshold else "#2a6f97" for v in s.values])
    ax.axvline(threshold, ls="--", color="black", label=f"gate {threshold}")
    ax.set_xlabel("recall on held-out clusters"); ax.set_title("Per-crop recall (test split)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ------------------------------------------------------------------------------------------- main
def tracking_uri(params: dict) -> str:
    import os
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    uri = params["mlflow"]["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = "sqlite:///" + (ROOT / uri[len("sqlite:///"):]).as_posix()
    return uri


def setup_mlflow(params: dict) -> str:
    mlflow.set_tracking_uri(tracking_uri(params))
    name = params["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlops" / "mlruns").as_uri())
    mlflow.set_experiment(name)
    return name


def run(params: dict, register: bool = True, shuffle_labels: bool = False, reports_subdir: str | None = None) -> int:
    t0 = time.time()
    seed, feats, target = params["seed"], params["data"]["features"], params["data"]["target"]
    problems = D.verify_manifest(params)
    if problems:
        print("[data] manifest mismatch:", problems); return 1
    df = D.load(params)
    tr, te, gtr, gte = D.split(df, params)
    le = LabelEncoder().fit(df[target])
    classes = list(le.classes_)
    Xtr, Xte = tr[feats].reset_index(drop=True), te[feats].reset_index(drop=True)
    ytr, yte = le.transform(tr[target]), le.transform(te[target])
    if shuffle_labels:   # failure drill: simulates a broken label join upstream; the gate must stop this model
        ytr = np.random.default_rng(seed).permutation(ytr)
        print("[drill] training labels shuffled - this model must FAIL the gate")
    skewed = skewed_columns(Xtr, params["preprocessing"]["skew_threshold"])
    water = water_classes(params)
    dhash, commit = D.data_hash(params), git_commit()
    reports = p(params["reports_dir"]) / reports_subdir if reports_subdir else p(params["reports_dir"])
    fig_dir = reports / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"[data] {len(df)} rows sha256={dhash[:12]} train={len(tr)} test={len(te)} skewed(yeo-johnson)={skewed}")

    setup_mlflow(params)
    common_tags = {"git_commit": commit, "git_dirty": str(git_dirty()), "data_sha256": dhash,
                   "split": params["data"]["split"]["method"]}
    rows = []
    with mlflow.start_run(run_name=f"pipeline-{utc_now()}") as parent:
        mlflow.set_tags(common_tags | {"stage": "pipeline", "drill": reports_subdir or "none"})
        mlflow.log_params({"seed": seed, "n_train": len(tr), "n_test": len(te), "skewed_power_transformed": ",".join(skewed),
                           "clusters_per_crop": params["data"]["split"]["clusters_per_crop"],
                           "cv_folds": params["data"]["split"]["cv_folds"]}
                          | {f"gate_{k}": v for k, v in params["gate"].items()})
        mlflow.log_artifact(str(ROOT / "mlops" / "params.yaml"))
        mlflow.log_artifact(str(p(params["data"]["manifest"])))
        for algo, hp in candidates(params):
            name = cand_name(algo, hp)
            scale = algo in params["preprocessing"]["scale_for"]
            pipe = make_pipeline(feats, skewed if scale else [], scale, make_estimator(algo, hp, seed))
            t = time.time()
            cv = cross_validate(pipe, Xtr, ytr, gtr, params["data"]["split"]["cv_folds"], seed, classes, water)
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tags(common_tags | {"stage": "candidate", "family": FAMILY[algo]})
                mlflow.log_params({"algorithm": algo, "scaled": scale, **{k: str(v) for k, v in hp.items()}})
                mlflow.log_metrics(cv | {"cv_seconds": time.time() - t})
            rows.append({"candidate": name, "algo": algo, "hp": hp, "family": FAMILY[algo]} | cv)
            print(f"[cv] {name:45s} f1={cv['cv_f1_macro']:.4f}±{cv['cv_f1_macro_std']:.4f} "
                  f"top3={cv['cv_top3_accuracy']:.4f} minrec={cv['cv_min_class_recall']:.3f}")

        best = sorted(rows, key=lambda r: (-r["cv_f1_macro"], -r["cv_top3_accuracy"], r["cv_log_loss"]))[0]
        print(f"[select] {best['candidate']} (highest training-CV macro-F1)")
        scale = best["algo"] in params["preprocessing"]["scale_for"]
        champion = make_pipeline(feats, skewed if scale else [], scale, make_estimator(best["algo"], best["hp"], seed)).fit(Xtr, ytr)
        proba = champion.predict_proba(Xte)
        test = evaluate(yte, proba, classes, water)

        # same configuration on a plain random stratified split, for comparison only (shows memorisation vs generalisation)
        a, b, ya, yb = train_test_split(df[feats], le.transform(df[target]), test_size=len(te) / len(df),
                                        stratify=df[target], random_state=seed)
        rnd = evaluate(yb, clone(champion).fit(a, ya).predict_proba(b), classes, water)

        gate = gate_check(test, params["gate"])
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items() if isinstance(v, (int, float))}
                           | {f"random_split_test_{k}": rnd[k] for k in ("accuracy", "f1_macro", "top3_accuracy", "min_class_recall")}
                           | {"gate_passed": int(gate["passed"])})
        mlflow.set_tags({"champion_candidate": best["candidate"], "gate": "passed" if gate["passed"] else "FAILED",
                         "worst_class": test["worst_class"]})

        plot_cv(rows, fig_dir / "cv_comparison.png")
        plot_confusion(yte, proba.argmax(1), classes, fig_dir / "confusion_test.png")
        plot_recall(test["per_class_recall"], params["gate"]["min_class_recall"], fig_dir / "per_class_recall.png")
        summary = {"trained_at_utc": utc_now(), "git_commit": commit, "data_sha256": dhash, "run_id": parent.info.run_id,
                   "n_train": len(tr), "n_test": len(te), "skewed_power_transformed": skewed, "champion": best["candidate"],
                   "candidates": rows, "test": test, "random_split_test": rnd, "gate": gate,
                   "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                                "mlflow": mlflow.__version__}}
        write_json(reports / "train_summary.json", summary)
        write_json(reports / "gate.json", gate | {"run_id": parent.info.run_id, "git_commit": commit, "at": utc_now()})
        for f in fig_dir.glob("*.png"):
            mlflow.log_artifact(str(f), "figures")
        for f in ("train_summary.json", "gate.json", "analysis.json"):
            if (reports / f).exists():
                mlflow.log_artifact(str(reports / f), "reports")

        shown = ("accuracy", "f1_macro", "top3_accuracy", "min_class_recall", "costly_error_rate")
        print("[test] " + " ".join(f"{k}={test[k]:.4f}" for k in shown)
              + f" worst={test['worst_class']}")
        print(f"[random-split, comparison only] f1={rnd['f1_macro']:.4f} top3={rnd['top3_accuracy']:.4f}")
        for k, c in gate["checks"].items():
            print(f"[gate] {k:18s} {c['value']:.4f} {c['op']} {c['threshold']}  {'PASS' if c['passed'] else 'FAIL'}")
        if not gate["passed"]:
            print("[gate] FAILED - nothing registered, nothing exported."); return 1

        if not register:
            print("[gate] passed (--no-register: skipping registry)"); return 0
        ref = reference_stats(Xtr, tr[target].reset_index(drop=True), params["monitoring"]["psi_bins"])
        # MLflow 3.x serialises sklearn models with skops, which refuses types it cannot audit (e.g. tree nodes).
        # The object was created a few lines above in this same process, so trusting exactly its own types is safe.
        import skops.io
        trusted = skops.io.get_untrusted_types(data=skops.io.dumps(champion))
        info = mlflow.sklearn.log_model(champion, name="model", input_example=Xtr.head(3), skops_trusted_types=trusted,
                                        signature=infer_signature(Xtr.head(50), champion.predict_proba(Xtr.head(50))))
        mlflow.log_dict({"classes": classes}, "model_extras/classes.json")
        mlflow.log_dict(ref, "model_extras/reference.json")
        client = MlflowClient()
        mv = mlflow.register_model(info.model_uri, params["mlflow"]["registered_model"],
                                   tags={"git_commit": commit, "data_sha256": dhash, "gate": "passed"})
        client.set_registered_model_alias(params["mlflow"]["registered_model"], params["mlflow"]["alias"], mv.version)
        client.update_model_version(params["mlflow"]["registered_model"], mv.version,
                                    description=f"{best['candidate']}; test f1_macro={test['f1_macro']:.4f}, "
                                                f"top3={test['top3_accuracy']:.4f}")

        card = {"name": params["mlflow"]["registered_model"], "version": int(mv.version), "alias": params["mlflow"]["alias"],
                "run_id": parent.info.run_id, "git_commit": commit, "data_sha256": dhash, "trained_at_utc": summary["trained_at_utc"],
                "algorithm": best["candidate"], "features": feats, "classes": classes,
                "metrics_test": {k: v for k, v in test.items() if k != "per_class_recall"}, "gate": gate,
                "versions": summary["versions"], "split": params["data"]["split"]["method"],
                "intended_use": "Rank the 22 crops of the training data for given soil N, P, K, pH and climate. "
                                "A probability is resemblance to training data, not a yield guarantee."}
        out = p(params["export_dir"]); out.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": champion, "classes": classes}, out / "model.joblib")
        write_json(out / "model_card.json", card)
        write_json(out / "reference.json", ref)
        print(f"[registry] {params['mlflow']['registered_model']} v{mv.version} @{params['mlflow']['alias']}  run={parent.info.run_id}")
        print(f"[export] {out.relative_to(ROOT)}  ({time.time() - t0:.0f}s total)")
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--algos", help="comma-separated subset of params.models (experiment only: never registered)")
    ap.add_argument("--shuffle-labels", action="store_true", help="failure drill: broken labels must fail the gate")
    a = ap.parse_args(argv)
    params = load_params()
    sub = None
    if a.algos:
        keep = [x.strip() for x in a.algos.split(",")]
        params["models"] = {k: v for k, v in params["models"].items() if k in keep}
        sub = "experiments/algos_" + "_".join(keep)
    if a.shuffle_labels:
        sub = "experiments/drill_shuffled_labels"
    # Only a full, unmodified pipeline run may become the champion.
    return run(params, register=not a.no_register and sub is None, shuffle_labels=a.shuffle_labels, reports_subdir=sub)


if __name__ == "__main__":
    sys.exit(main())
