"""Phase 5 - SHAP explanations.

SHAP = SHapley Additive exPlanations. For one prediction, SHAP splits the model's output for a given
crop into additive contributions from each input feature (positive = pushes towards that crop,
negative = pushes away), relative to the model's average output on background data.

What is explained: the UNCALIBRATED base classifier of the selected algorithm, fitted on the full
training split (`bundle["base_model"]`). The probabilities shown to the farmer come from the calibrated
wrapper around the same algorithm; training records how often the two agree on the top-1 / top-3 crops.
Output space: probability for Random Forest / Decision Tree; log-odds ("margin") for boosted trees.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from . import config as C

_TREE_NAMES = {"random_forest", "decision_tree", "xgboost", "lightgbm", "catboost"}
STRENGTH_NOTE = ("Strength words are a presentation choice: a feature is 'strong' if it carries >= 30% of the "
                 "total absolute SHAP contribution for that crop, 'moderate' if >= 10%, otherwise 'slight'.")


def _to_nfc(values, n_classes: int) -> np.ndarray:
    """Normalise SHAP output (list-of-arrays in old shap, 3-D array in new shap) to (samples, features, classes)."""
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.ndim == 2:  # single output
        values = values[:, :, None]
    if values.shape[-1] != n_classes and values.shape[1] == n_classes:
        values = np.transpose(values, (0, 2, 1))
    return values


def _expected(explainer, n_classes: int) -> np.ndarray:
    ev = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float))
    return ev if len(ev) == n_classes else np.full(n_classes, ev[0])


def build_explainer(bundle):
    base = bundle["base_model"]
    if bundle["model_name"] in _TREE_NAMES:
        return shap.TreeExplainer(base)
    # SVM / Naive Bayes: model-agnostic KernelExplainer on predict_proba (slower; background summarised)
    bg = shap.kmeans(np.asarray(bundle["shap_background"], float), 15)
    return shap.KernelExplainer(base.predict_proba, bg)


def shap_values_for(bundle, X: pd.DataFrame, explainer=None):
    """Return (values[n, features, classes], expected_value[classes])."""
    n_classes = len(bundle["classes"])
    explainer = explainer or build_explainer(bundle)
    Xv = X[list(bundle["features"])].to_numpy(float)
    if isinstance(explainer, shap.KernelExplainer):
        sv = explainer.shap_values(Xv, nsamples=300, silent=True)
    else:
        sv = explainer.shap_values(Xv)
    return _to_nfc(sv, n_classes), _expected(explainer, n_classes)


def _strength(share: float) -> str:
    return "strong" if share >= 0.30 else "moderate" if share >= 0.10 else "slight"


def explain_prediction(bundle, x_row: pd.DataFrame, crops: list[str], explainer=None) -> dict:
    """SHAP explanation for ONE input row and the requested crops (actual model, actual input)."""
    classes = list(bundle["classes"])
    values, expected = shap_values_for(bundle, x_row, explainer)
    out = {}
    for crop in crops:
        ci = classes.index(crop)
        sv = values[0, :, ci]
        total = float(np.abs(sv).sum()) or 1.0
        contribs = []
        for j, f in enumerate(bundle["features"]):
            share = abs(sv[j]) / total
            contribs.append({"feature": f, "label": C.FEATURE_LABELS[f], "input_value": float(x_row.iloc[0][f]),
                             "shap_value": float(sv[j]), "share_of_total": float(share),
                             "direction": "supports" if sv[j] > 0 else "works against" if sv[j] < 0 else "neutral",
                             "strength": _strength(share)})
        contribs.sort(key=lambda d: -abs(d["shap_value"]))
        out[crop] = {"expected_value": float(expected[ci]), "contributions": contribs,
                     "output_space": "probability" if bundle["model_name"] in {"random_forest", "decision_tree", "naive_bayes", "svm"} else "log-odds (margin)"}
    return out


def plain_language(crop: str, contribs: list[dict], top_n: int = 4) -> list[str]:
    """Farmer/student-readable sentences generated directly from the SHAP values."""
    lines = []
    for c in contribs[:top_n]:
        if c["direction"] == "neutral":
            continue
        verb = "supports" if c["direction"] == "supports" else "works against"
        lines.append(f"{c['label']} = {c['input_value']:g} {verb} {crop.title()} ({c['strength']} influence).")
    return lines


def shap_bar_figure(crop: str, contribs: list[dict]):
    cs = sorted(contribs, key=lambda d: d["shap_value"])
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.barh([f"{c['label'].split(' (')[0]} = {c['input_value']:g}" for c in cs], [c["shap_value"] for c in cs],
            color=["#2e7d32" if c["shap_value"] > 0 else "#c62828" for c in cs])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP value (green = pushes towards this crop, red = pushes away)")
    ax.set_title(f"Factors influencing the model's score for {crop.title()}")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- technical report
def generate_global_report(bundle, X_test: pd.DataFrame, out_dir: Path = C.SHAP_DIR, max_samples: int = 400):
    """Global SHAP report on (a sample of) the TEST split: mean |SHAP| per feature, overall and per crop."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    kernel = bundle["model_name"] not in _TREE_NAMES
    Xs = X_test.sample(n=min(60 if kernel else max_samples, len(X_test)), random_state=C.RANDOM_STATE)
    values, _ = shap_values_for(bundle, Xs)
    classes = list(bundle["classes"])
    mean_abs = np.abs(values).mean(axis=0)                       # (features, classes)
    feats = list(bundle["features"])
    per_class = pd.DataFrame(mean_abs, index=feats, columns=classes)
    per_class.to_csv(out_dir / "mean_abs_shap_per_crop.csv")
    overall = per_class.mean(axis=1).sort_values()
    overall.to_csv(out_dir / "mean_abs_shap_overall.csv", header=["mean_abs_shap_over_crops"])

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh([C.FEATURE_LABELS[f].split(" (")[0] for f in overall.index], overall.values, color="#2e7d32")
    ax.set_xlabel("Mean |SHAP value| (averaged over crops and test samples)")
    ax.set_title(f"Global feature influence - {bundle['model_name']}")
    fig.tight_layout(); fig.savefig(out_dir / "global_importance.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    im = ax.imshow(per_class.values, aspect="auto", cmap="Greens")
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(feats)), feats)
    ax.set_title("Mean |SHAP| per crop and feature"); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(out_dir / "per_crop_heatmap.png", dpi=130); plt.close(fig)

    (out_dir / "README.txt").write_text(
        "SHAP = SHapley Additive exPlanations.\n"
        f"Model explained: {bundle['model_name']} (uncalibrated base classifier fitted on the training split).\n"
        f"Computed on {len(Xs)} test-split rows (explanations only; nothing here is used for model selection).\n"
        + STRENGTH_NOTE + "\n", encoding="utf-8")
    return per_class
