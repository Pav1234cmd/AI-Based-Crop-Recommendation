"""Sklearn-compatible estimator factory so all algorithm families expose string crop labels."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


class LabelMappedXGBClassifier(BaseEstimator, ClassifierMixin):
    """Wrap XGBClassifier with internal LabelEncoder so it accepts string class names natively."""

    def __init__(self, n_estimators: int = 200, max_depth: int = 6, learning_rate: float = 0.1, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._le = LabelEncoder()
        y_enc = self._le.fit_transform(y)
        self.classes_ = self._le.classes_
        self._clf = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=1,
            verbosity=0,
        )
        self._clf.fit(X, y_enc)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]


def build_candidate(cand_cfg: dict[str, Any], seed: int) -> BaseEstimator:
    """Instantiate an unfitted estimator or Pipeline from a params.yaml candidate entry."""
    family = cand_cfg["family"]
    params = dict(cand_cfg.get("params") or {})
    if family == "naive_bayes":
        est: BaseEstimator = GaussianNB(**params)
    elif family == "linear":
        est = LogisticRegression(random_state=seed, **params)
    elif family == "tree_ensemble":
        est = RandomForestClassifier(random_state=seed, n_jobs=1, **params)
    elif family == "gradient_boosting":
        est = LabelMappedXGBClassifier(random_state=seed, **params)
    elif family == "kernel_margin":
        est = CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed, **params), ensemble=False)
    else:
        raise ValueError(f"Unsupported model family: {family}")

    if cand_cfg.get("use_scaler", False):
        return Pipeline([("scaler", StandardScaler()), ("clf", est)])
    return est
