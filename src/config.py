"""Central paths and constants (no machine-specific paths, no secrets)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "crop_recommendation.csv"
KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
RANKING_WEIGHTS_PATH = PROJECT_ROOT / "config" / "ranking_weights.yaml"

MODEL_DIR = PROJECT_ROOT / "models" / "trained_models"
MODEL_PATH = MODEL_DIR / "crop_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
CM_DIR = REPORTS_DIR / "confusion_matrices"
CALIB_DIR = REPORTS_DIR / "calibration"
SHAP_DIR = REPORTS_DIR / "shap"

# The ONLY features the core ML model uses (7 raw features, same names as the dataset columns).
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

# Display names. N/P/K units are deliberately NOT stated: the dataset source available
# during development does not establish them (see README "Unit handling").
FEATURE_LABELS = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm, see rainfall convention)",
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TOP_K = 3

# Indian crop seasons. Simplified, NON-overlapping calendar windows used ONLY to average rainfall
# (configurable approximation - real sowing/harvest windows vary by region and crop).
SEASONS = ["kharif", "rabi", "zaid"]
SEASON_MONTHS = {"kharif": [6, 7, 8, 9, 10], "rabi": [11, 12, 1, 2], "zaid": [3, 4, 5]}

# ---- model variants -------------------------------------------------------------------------------------------
# Same dataset, same leak-free pipeline, different input subsets. The app picks the richest variant the farmer's
# inputs allow, so a recommendation is still possible when no (or only partial) soil data is available.
CLIMATE = ["temperature", "humidity", "rainfall"]
VARIANTS = {
    "full":        FEATURES,                                   # soil N, P, K, pH + weather
    "climate_npk": ["N", "P", "K"] + CLIMATE,                  # N, P, K + weather (no pH)
    "climate_ph":  ["ph"] + CLIMATE,                           # pH + weather (N, P, K not provided)
    "climate":     CLIMATE,                                    # weather only (no soil values)
}


def variant_paths(name: str):
    """(model path, metadata path, reports dir) for a variant. 'full' keeps the original file names."""
    if name == "full":
        return MODEL_PATH, METADATA_PATH, REPORTS_DIR
    return MODEL_DIR / f"crop_model_{name}.joblib", MODEL_DIR / f"model_metadata_{name}.json", REPORTS_DIR / "variants" / name
