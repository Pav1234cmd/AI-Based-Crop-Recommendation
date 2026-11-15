"""Compare the Crop Recommendation dataset with FAO EcoCrop ranges and save the result.
    python tools/dataset_vs_ecocrop.py
Outputs reports/metrics/dataset_vs_fao_ecocrop.csv and .json (descriptive only - nothing here is used for training)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src.data_preprocessing import clean_dataset, load_dataset
from src.reference_check import dataset_agreement

df = clean_dataset(load_dataset())
agree = dataset_agreement(df)
agree.round(4).to_csv(C.METRICS_DIR / "dataset_vs_fao_ecocrop.csv")
summary = {
    "n_crops": int(len(agree)),
    "mean_share_in_possible_range": {k: float(agree[f"{k}_in_possible"].mean()) for k in ("temperature_c", "annual_rainfall_mm", "ph")},
    "mean_share_in_optimal_range": {k: float(agree[f"{k}_in_optimal"].mean()) for k in ("temperature_c", "annual_rainfall_mm", "ph")},
    "rainfall_reading": "dataset rainfall x 12 compared with FAO ANNUAL rainfall (monthly-scale hypothesis)",
    "rainfall_read_as_annual_share_in_possible": float(sum(
        ((df[df.label == c].rainfall >= r["annual_rainfall_mm"]["abs_min"]) & (df[df.label == c].rainfall <= r["annual_rainfall_mm"]["abs_max"])).mean()
        for c, r in __import__("src.reference_check", fromlist=["x"]).load_ranges()["crops"].items()) / len(agree)),
    "largest_gaps": {
        "possible_range_lt_0.9": {c: {k: round(float(agree.loc[c, f"{k}_in_possible"]), 2) for k in ("temperature_c", "annual_rainfall_mm", "ph")
                                      if agree.loc[c, f"{k}_in_possible"] < 0.9} for c in agree.index
                                  if any(agree.loc[c, f"{k}_in_possible"] < 0.9 for k in ("temperature_c", "annual_rainfall_mm", "ph"))},
    },
    "caveat": "FAO EcoCrop values are expert opinion; disagreement can come from either side (dataset or reference).",
}
(C.METRICS_DIR / "dataset_vs_fao_ecocrop.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
