"""Phase 1 - dataset loading, validation, leakage inspection and splitting.

Order of operations (leakage prevention):
    raw data -> schema/value validation -> duplicate + near-duplicate inspection
    -> STRATIFIED train/test split -> (training-only preprocessing, inside sklearn Pipelines)

Nothing in this module fits a statistic on the full dataset. Inspection helpers only *report*.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from .config import DATA_PATH, FEATURES, RANDOM_STATE, TARGET, TEST_SIZE


class DatasetError(Exception):
    """Raised when the dataset is missing or invalid."""


class InputValidationError(ValueError):
    """Raised when user-supplied model inputs are invalid (message is farmer-readable)."""


# --------------------------------------------------------------------------- loading
def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DatasetError(
            f"Dataset not found at '{path}'. Place the Crop Recommendation CSV there "
            "(columns: N, P, K, temperature, humidity, ph, rainfall, label)."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # unreadable / malformed file
        raise DatasetError(f"Could not read dataset '{path}': {exc}") from exc
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise DatasetError(f"Dataset is missing required columns: {missing}")
    if len(df) == 0:
        raise DatasetError("Dataset is empty.")
    non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise DatasetError(f"Feature columns must be numeric, found non-numeric: {non_numeric}")


# ------------------------------------------------------------------- data-quality report
@dataclass
class QualityReport:
    n_rows: int
    n_classes: int
    missing_values: int
    exact_duplicate_rows: int
    class_counts: dict
    class_balance_ratio: float          # max count / min count
    feature_ranges: dict                # {feature: {"min":..,"max":..}}  (descriptive only)
    near_duplicate_pairs: int
    near_duplicate_threshold_std: float
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def count_near_duplicates(X: pd.DataFrame, y: pd.Series | None = None, threshold_std: float = 0.05) -> int:
    """Count rows whose nearest *other* row (same label if y given) is within `threshold_std`
    standard deviations (Euclidean, per-feature std). Purely diagnostic - the scaling used here
    is NOT carried into any model."""
    Xv = X[FEATURES].to_numpy(dtype=float)
    scale = Xv.std(axis=0)
    scale[scale == 0] = 1.0
    Z = Xv / scale
    count = 0
    groups = [np.arange(len(Z))] if y is None else [np.where(y.to_numpy() == c)[0] for c in np.unique(y)]
    for idx in groups:
        if len(idx) < 2:
            continue
        nn = NearestNeighbors(n_neighbors=2).fit(Z[idx])
        d, _ = nn.kneighbors(Z[idx])
        count += int((d[:, 1] < threshold_std).sum())
    return count


def quality_report(df: pd.DataFrame, near_dup_threshold_std: float = 0.05) -> QualityReport:
    validate_schema(df)
    counts = df[TARGET].value_counts().to_dict()
    n_missing = int(df[FEATURES + [TARGET]].isna().sum().sum())
    n_dup = int(df.duplicated().sum())
    ratio = float(max(counts.values()) / min(counts.values()))
    warnings = []
    if n_missing:
        warnings.append(f"{n_missing} missing values present; rows with NaN will be dropped by clean_dataset().")
    if n_dup:
        warnings.append(f"{n_dup} exact duplicate rows present; clean_dataset() drops them.")
    if ratio > 1.5:
        warnings.append(f"Classes are imbalanced (max/min = {ratio:.2f}); consider class weights.")
    rng = {c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in FEATURES}
    near = count_near_duplicates(df, df[TARGET], near_dup_threshold_std)
    return QualityReport(
        n_rows=len(df), n_classes=len(counts), missing_values=n_missing,
        exact_duplicate_rows=n_dup, class_counts={str(k): int(v) for k, v in counts.items()},
        class_balance_ratio=ratio, feature_ranges=rng, near_duplicate_pairs=near,
        near_duplicate_threshold_std=near_dup_threshold_std, warnings=warnings,
    )


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop NaN rows and exact duplicates, normalise labels. Row-wise only: no statistic is
    learned from the data here, so doing this before the split cannot leak."""
    validate_schema(df)
    out = df[FEATURES + [TARGET]].dropna().drop_duplicates().copy()
    out[TARGET] = out[TARGET].astype(str).str.strip().str.lower()
    # Physical sanity (these are hard physical limits, not tuned to the data)
    bad = (out["ph"] < 0) | (out["ph"] > 14) | (out["humidity"] < 0) | (out["humidity"] > 100) \
        | (out["rainfall"] < 0) | (out[["N", "P", "K"]] < 0).any(axis=1)
    if bad.any():
        raise DatasetError(f"{int(bad.sum())} rows violate physical limits (pH 0-14, humidity 0-100, non-negative N/P/K/rainfall).")
    return out.reset_index(drop=True)


# ------------------------------------------------------------------------------ splitting
def split_data(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Stratified hold-out split. Returns (X_train, X_test, y_train, y_test) preserving the
    ORIGINAL row index so that tests/reports can prove the two sets are disjoint."""
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def cross_split_overlap(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    """Diagnostics proving no leakage: shared index labels, shared identical rows."""
    idx_overlap = set(X_train.index) & set(X_test.index)
    merged = X_train[FEATURES].merge(X_test[FEATURES].drop_duplicates(), on=FEATURES, how="inner")
    return {"shared_row_indices": len(idx_overlap), "identical_feature_rows_shared": len(merged)}


def test_to_train_near_duplicate_share(X_train, X_test, threshold_std: float = 0.05) -> float:
    """Share of test rows that have a training row within `threshold_std` std (diagnostic only,
    reported in metadata; compare with the ~29% found in the reference repository's noisy split)."""
    a = X_train[FEATURES].to_numpy(float)
    scale = a.std(axis=0)
    scale[scale == 0] = 1.0
    nn = NearestNeighbors(n_neighbors=1).fit(a / scale)
    d, _ = nn.kneighbors(X_test[FEATURES].to_numpy(float) / scale)
    return float((d[:, 0] < threshold_std).mean())


# ----------------------------------------------------------------------- input validation
def validate_model_input(values: dict, training_ranges: dict | None = None, features: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Validate the model inputs coming from the UI/API for the given feature subset (default: all 7).

    Returns (single-row DataFrame in `features` order, warnings).
    Raises InputValidationError with a readable message for hard errors.
    Out-of-training-range values only produce WARNINGS (the model would extrapolate).
    """
    features = list(features or FEATURES)
    errors, row = [], {}
    for f in features:
        v = values.get(f)
        if v is None or (isinstance(v, str) and not v.strip()):
            errors.append(f"'{f}' is missing.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"'{f}' must be a number (got {v!r}).")
            continue
        if math.isnan(v) or math.isinf(v):
            errors.append(f"'{f}' must be a finite number.")
            continue
        row[f] = v

    if not errors:
        for f in ("N", "P", "K"):
            if f in row and row[f] < 0:
                errors.append(f"{f} cannot be negative.")
        if "ph" in row and not 0 <= row["ph"] <= 14:
            errors.append("Soil pH must be between 0 and 14.")
        if "humidity" in row and not 0 <= row["humidity"] <= 100:
            errors.append("Humidity must be between 0 and 100 %.")
        if "rainfall" in row and row["rainfall"] < 0:
            errors.append("Rainfall cannot be negative.")
        if "temperature" in row and not -30 <= row["temperature"] <= 60:
            errors.append("Temperature must be between -30 and 60 °C.")
    if errors:
        raise InputValidationError(" ".join(errors))

    warnings = []
    if training_ranges:
        for f in features:
            lo, hi = training_ranges[f]["min"], training_ranges[f]["max"]
            if row[f] < lo or row[f] > hi:
                warnings.append(
                    f"{f} = {row[f]:g} is outside the range seen in training data ({lo:g} to {hi:g}); "
                    "the model is extrapolating, so treat the result with extra caution."
                )
    return pd.DataFrame([row], columns=features), warnings
