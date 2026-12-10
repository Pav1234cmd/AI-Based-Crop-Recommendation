"""Preprocessing. Every step is decided from the TRAINING split and justified in mlops/reports/analysis.json:

* no imputation        - 0 missing values (measured)
* no de-duplication    - 0 exact duplicates (measured)
* no resampling        - classes are balanced (100 rows per crop, ratio 1.0)
* no outlier removal   - IQR "outliers" (e.g. K > 150) belong almost entirely to two crops (apple, grapes),
                         so they are real signal, not noise
* Yeo-Johnson power    - only for scale-sensitive models, on columns whose |training skewness| exceeds the threshold
  transform              (K is right-skewed, humidity LEFT-skewed, so log1p would be wrong for humidity;
                          Yeo-Johnson corrects skew in both directions and standardises)
* StandardScaler       - only for scale-sensitive models (feature ranges differ by ~2 orders of magnitude);
                         tree models and Naive Bayes are scale-invariant per feature
All fitting happens inside a sklearn Pipeline, so in CV it is refitted on each training fold (no leakage).
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import skew
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler


def skewed_columns(X_train: pd.DataFrame, threshold: float) -> list[str]:
    return [c for c in X_train.columns if abs(float(skew(X_train[c]))) > threshold]


def build_preprocessor(features: list[str], skewed: list[str], scale: bool):
    if not scale:
        return "passthrough"
    rest = [f for f in features if f not in skewed]
    steps = []
    if skewed:
        steps.append(("power", PowerTransformer(method="yeo-johnson", standardize=True), skewed))
    if rest:
        steps.append(("scale", StandardScaler(), rest))
    return ColumnTransformer(steps)


def make_pipeline(features: list[str], skewed: list[str], scale: bool, estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(features, skewed, scale)), ("clf", estimator)])
