"""Evaluation helpers + report writers (Phase 3/4).

Top-3 accuracy = share of samples whose TRUE crop is among the model's three highest-probability
classes. Precision / recall / F1 are macro-averaged over the 22 crop classes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from .calibration import reliability_table


RANK_RESOLUTION = 1e-3  # = the 0.1% resolution at which probabilities are displayed


def rank_classes(proba: np.ndarray, tiebreak: np.ndarray | None = None, resolution: float = RANK_RESOLUTION) -> np.ndarray:
    """Class indices ordered best-first for every row.

    Without `tiebreak`: plain descending order. With `tiebreak` (the uncalibrated model's probabilities):
    primary probabilities are compared at `resolution` (0.1 percentage points, the display resolution);
    classes that look identical at that resolution are ordered by the tiebreak probabilities. This is
    needed because isotonic calibration produces many exact zeros / ~1e-200 values in the tail, whose
    relative order is numerical noise. The probabilities themselves are never altered."""
    if tiebreak is None:
        return np.argsort(-proba, axis=1, kind="stable")
    rounded = np.round(proba / resolution) * resolution
    return np.array([np.lexsort((-tiebreak[i], -rounded[i])) for i in range(len(proba))])


def top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int = 3, tiebreak: np.ndarray | None = None) -> float:
    topk = rank_classes(proba, tiebreak)[:, :k]
    return float(np.mean([t in row for t, row in zip(y_true, topk)]))


def evaluate_predictions(y_true, proba, k: int = 3, tiebreak: np.ndarray | None = None) -> dict:
    y_pred = rank_classes(proba, tiebreak)[:, 0]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f"top{k}_accuracy": top_k_accuracy(y_true, proba, k, tiebreak),
    }


def save_confusion_matrix(y_true, y_pred, class_names, png_path: Path, title: str):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(Path(png_path).with_suffix(".csv"))
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=8)
    ax.set_xlabel("Predicted crop"); ax.set_ylabel("True crop"); ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
    fig.savefig(png_path, dpi=130); plt.close(fig)


def save_reliability_plot(curves: dict, png_path: Path, title: str):
    """curves: {label: (y_true, proba)} -> top-label reliability diagram."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for label, (y, p) in curves.items():
        rows = [r for r in reliability_table(y, p) if r["count"]]
        ax.plot([r["mean_confidence"] for r in rows], [r["accuracy"] for r in rows], "o-", label=label)
    ax.set_xlabel("Mean predicted confidence (top class)"); ax.set_ylabel("Observed accuracy")
    ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(png_path, dpi=130); plt.close(fig)


def comparison_dataframe(cv_results: dict, test_results: dict, selected: str) -> pd.DataFrame:
    rows = []
    for name in cv_results:
        cv, te = cv_results[name], test_results[name]
        rows.append({
            "Model": name + (" (selected)" if name == selected else ""),
            "CV Accuracy": f"{cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}",
            "CV Macro-F1": f"{cv['f1_macro_mean']:.4f} ± {cv['f1_macro_std']:.4f}",
            "CV Top-3": f"{cv['top3_accuracy_mean']:.4f}",
            "CV Log loss": f"{cv['log_loss_mean']:.4f}",
            "Test Accuracy": f"{te['accuracy']:.4f}",
            "Test Precision": f"{te['precision_macro']:.4f}",
            "Test Recall": f"{te['recall_macro']:.4f}",
            "Test F1": f"{te['f1_macro']:.4f}",
            "Test Top-3": f"{te['top3_accuracy']:.4f}",
        })
    return pd.DataFrame(rows)


def write_json(obj, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
