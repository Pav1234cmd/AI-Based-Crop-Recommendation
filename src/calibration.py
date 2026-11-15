"""Phase 4 - probability calibration and calibration metrics.

Calibration methods compared: 'sigmoid' (Platt) and 'isotonic'. The comparison is done with
cross-validation on the TRAINING split only (fold-wise, nested), and the method with the lowest
cross-validated log loss is selected. The uncalibrated model is reported as a reference baseline.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from .config import CV_FOLDS, RANDOM_STATE

CALIBRATION_METHODS = ("sigmoid", "isotonic")
INNER_CV = 3  # inner folds used by CalibratedClassifierCV (same for comparison and final fit)


def make_calibrated(estimator, method: str, cv: int = INNER_CV) -> CalibratedClassifierCV:
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"Unknown calibration method '{method}'")
    return CalibratedClassifierCV(estimator=clone(estimator), method=method, cv=cv)


def multiclass_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Multi-class Brier score = mean over samples of sum_k (p_k - 1[y=k])^2 (lower is better, 0..2)."""
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def reliability_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Top-label reliability: bin by the confidence of the predicted class, compare with accuracy."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        rows.append({
            "bin": f"{lo:.1f}-{hi:.1f}", "count": n,
            "mean_confidence": float(conf[mask].mean()) if n else None,
            "accuracy": float(correct[mask].mean()) if n else None,
        })
    return rows


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    n = len(y_true)
    ece = 0.0
    for r in reliability_table(y_true, proba, n_bins):
        if r["count"]:
            ece += r["count"] / n * abs(r["accuracy"] - r["mean_confidence"])
    return float(ece)


def calibration_metrics(y_true, proba) -> dict:
    n_classes = proba.shape[1]
    return {
        "log_loss": float(log_loss(y_true, proba, labels=list(range(n_classes)))),
        "brier_score": multiclass_brier(y_true, proba),
        "ece_top_label_10bins": expected_calibration_error(y_true, proba),
    }


def compare_calibration(estimator, X, y, folds: int = CV_FOLDS, seed: int = RANDOM_STATE) -> dict:
    """Out-of-fold probabilities for {uncalibrated, sigmoid, isotonic} on training data only."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    n_classes = len(np.unique(y))
    oof = {m: np.zeros((len(y), n_classes)) for m in ("uncalibrated",) + CALIBRATION_METHODS}
    for tr, va in skf.split(X, y):
        base = clone(estimator).fit(X[tr], y[tr])
        oof["uncalibrated"][va] = base.predict_proba(X[va])
        for m in CALIBRATION_METHODS:
            oof[m][va] = make_calibrated(estimator, m).fit(X[tr], y[tr]).predict_proba(X[va])
    results = {name: calibration_metrics(y, p) for name, p in oof.items()}
    chosen = min(CALIBRATION_METHODS, key=lambda m: results[m]["log_loss"])
    return {"cv_results": results, "selected_method": chosen,
            "selection_rule": f"lowest {folds}-fold CV log loss on the training split among {list(CALIBRATION_METHODS)}",
            "oof_probabilities": oof}
