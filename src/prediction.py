"""Core ML prediction: load trained artefacts, validate input, return Top-K crops with calibrated
model probabilities.

IMPORTANT: the probability is the calibrated model probability that the input resembles a crop class in
the training data. It is NOT a guarantee of farm success or yield, and it is never modified by farmer
preferences (those are handled separately in ranking.py).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data_preprocessing import InputValidationError, validate_model_input
from .evaluate_models import rank_classes

PROBABILITY_DISCLAIMER = (
    "Model probability represents how strongly the input resembles the crop classes in the training data. "
    "It is NOT a guarantee of farm success or yield."
)


class ModelNotAvailableError(RuntimeError):
    """Model files are missing, unreadable or incompatible. Message tells the user how to fix it."""


def format_probability(p: float) -> str:
    if p > 0.999:
        return ">99.9%"
    if p < 0.001:
        return "<0.1%"
    return f"{p * 100:.1f}%"


class CropRecommender:
    def __init__(self, bundle: dict, metadata: dict):
        self.bundle, self.metadata = bundle, metadata
        self.classes: list[str] = list(bundle["classes"])
        self.model_name: str = bundle["model_name"]
        self.features: list[str] = list(bundle["features"])
        self.variant: str = bundle.get("variant", "full")
        self.training_ranges = metadata.get("training_ranges")

    # ---- loading ---------------------------------------------------------------------------
    @classmethod
    def load(cls, model_path: Path | None = None, metadata_path: Path | None = None, variant: str = "full") -> "CropRecommender":
        hint = "Train the model first:  python -m src.train_models"
        if variant not in C.VARIANTS:
            raise ModelNotAvailableError(f"Unknown model variant '{variant}'. Choose from {list(C.VARIANTS)}.")
        default_model, default_meta, _ = C.variant_paths(variant)
        model_path, metadata_path = Path(model_path or default_model), Path(metadata_path or default_meta)
        if not model_path.exists():
            raise ModelNotAvailableError(f"Trained model not found at '{model_path}'. {hint}")
        if not metadata_path.exists():
            raise ModelNotAvailableError(f"Model metadata not found at '{metadata_path}'. {hint}")
        try:
            bundle = joblib.load(model_path)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelNotAvailableError(
                f"Could not load the trained model ({type(exc).__name__}: {exc}). It may have been saved with a "
                f"different library version. {hint}") from exc
        for key in ("calibrated_model", "base_model", "classes", "features", "model_name"):
            if key not in bundle:
                raise ModelNotAvailableError(f"Model file is incomplete (missing '{key}'). {hint}")
        if list(bundle["features"]) != list(C.VARIANTS[variant]):
            raise ModelNotAvailableError(f"Model features {bundle['features']} do not match expected {C.VARIANTS[variant]}. {hint}")
        import sklearn
        trained_with = metadata.get("versions", {}).get("scikit-learn")
        if trained_with and trained_with != sklearn.__version__:
            warnings.warn(f"Model trained with scikit-learn {trained_with}, running {sklearn.__version__}; retrain if results look wrong.")
        return cls(bundle, metadata)

    # ---- prediction ------------------------------------------------------------------------
    def validate(self, values: dict) -> tuple[pd.DataFrame, list[str]]:
        return validate_model_input(values, self.training_ranges, self.features)

    def predict_proba(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xv = X[self.features].to_numpy(float)
        return self.bundle["calibrated_model"].predict_proba(Xv), self.bundle["base_model"].predict_proba(Xv)

    def predict_top_k(self, X: pd.DataFrame, k: int = C.TOP_K) -> list[dict]:
        """Top-k crops for a single-row DataFrame. Probabilities come straight from the model
        (calibrated); exact ties are ordered by the uncalibrated probability."""
        if len(X) != 1:
            raise ValueError("predict_top_k expects exactly one row.")
        p_cal, p_base = self.predict_proba(X)
        order = rank_classes(p_cal, p_base)[0][:k]  # 0.1%-resolution ties -> uncalibrated order
        return [{"rank": i + 1, "crop": self.classes[j], "probability": float(p_cal[0, j]),
                 "probability_text": format_probability(float(p_cal[0, j])),
                 "uncalibrated_probability": float(p_base[0, j])} for i, j in enumerate(order)]

    def rank_all(self, X: pd.DataFrame) -> list[dict]:
        """Every crop, best first (same ordering rule as the Top-K), so any crop the farmer asks about can be located."""
        p_cal, p_base = self.predict_proba(X)
        order = rank_classes(p_cal, p_base)[0]
        return [{"rank": i + 1, "crop": self.classes[j], "probability": float(p_cal[0, j]),
                 "probability_text": format_probability(float(p_cal[0, j]))} for i, j in enumerate(order)]

    def recommend(self, values: dict, k: int = C.TOP_K) -> dict:
        X, warns = self.validate(values)
        return {"input": X, "warnings": warns, "top_k": self.predict_top_k(X, k), "all_ranked": self.rank_all(X),
                "model": self.model_name, "variant": self.variant, "features": self.features,
                "calibration": self.bundle.get("calibration_method"), "disclaimer": PROBABILITY_DISCLAIMER}


# ------------------------------------------------------------------------------------ variants / modes
CLIMATE_REQUIRED = C.CLIMATE


def _has(values: dict, key: str) -> bool:
    v = values.get(key)
    return v is not None and not (isinstance(v, str) and not v.strip())


def choose_variant(values: dict) -> tuple[str, list[str]]:
    """Pick the richest model the available inputs allow. Returns (variant, ignored_keys).

    Weather (temperature, humidity, rainfall) is always required. Soil values are optional:
      N, P, K, pH all present      -> 'full'
      N, P, K present, no pH       -> 'climate_npk'
      pH present, N/P/K not all    -> 'climate_ph'   (any lone N / P / K entries are ignored)
      no usable soil values        -> 'climate'      (weather only)
    Partial N/P/K (e.g. only N) is never fed to a model; it is reported as ignored."""
    missing = [k for k in CLIMATE_REQUIRED if not _has(values, k)]
    if missing:
        raise InputValidationError("Weather values are required: missing " + ", ".join(missing) + ".")
    npk = all(_has(values, k) for k in ("N", "P", "K"))
    ph = _has(values, "ph")
    variant = "full" if npk and ph else "climate_npk" if npk else "climate_ph" if ph else "climate"
    used = set(C.VARIANTS[variant])
    ignored = [k for k in ("N", "P", "K", "ph") if _has(values, k) and k not in used]
    return variant, ignored


class RecommenderSet:
    """All trained variants. `recommend(values)` automatically uses the best variant for the inputs given."""

    def __init__(self, recommenders: dict[str, CropRecommender]):
        if "full" not in recommenders:
            raise ModelNotAvailableError("The full model is missing. Train first:  python -m src.train_models")
        self.models = recommenders
        self.full = recommenders["full"]
        self.metadata = self.full.metadata

    @classmethod
    def load(cls) -> "RecommenderSet":
        found = {}
        for name in C.VARIANTS:
            model_path, meta_path, _ = C.variant_paths(name)
            if name == "full" or (model_path.exists() and meta_path.exists()):
                found[name] = CropRecommender.load(variant=name)
        return cls(found)

    def recommend(self, values: dict, k: int = C.TOP_K) -> dict:
        variant, ignored = choose_variant(values)
        if variant not in self.models:                     # e.g. variant files not trained yet -> fall back to a poorer but available one
            for fallback in ("climate_ph", "climate_npk", "climate", "full"):
                if fallback in self.models and set(C.VARIANTS[fallback]) <= {f for f in C.FEATURES if _has(values, f)}:
                    variant = fallback; break
            else:
                raise ModelNotAvailableError(f"No trained model for the inputs given (variant '{variant}'). Train first:  python -m src.train_models")
        res = self.models[variant].recommend({f: values.get(f) for f in C.VARIANTS[variant]}, k)
        used = set(C.VARIANTS[variant])
        res["ignored"] = [f for f in ("N", "P", "K", "ph") if _has(values, f) and f not in used]
        md = self.models[variant].metadata
        sel = md["test_results_selected_calibrated"][md["calibration"]["selected_method"]]
        res["mode_metrics"] = {"top1": sel["accuracy"], "top3": sel["top3_accuracy"], "n_test": md["split"]["n_test"]}
        res["rec"] = self.models[variant]
        return res
