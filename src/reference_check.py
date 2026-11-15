"""Independent reference check against FAO EcoCrop requirement ranges.

This is a SECOND OPINION that does not use the ML model or the training dataset:
  your temperature / annual rainfall / soil pH  vs  FAO's published ranges for the crop.
It never changes the model's probabilities or the farmer-fit ranking; it only reports where conditions look
outside what FAO lists as possible/optimal. EcoCrop values are expert opinion, not exact (see data/knowledge_base/ecocrop_ranges.json).

Units: temperature = average growing temperature (deg C), rainfall = ANNUAL total (mm), pH = soil pH in water.
"""
from __future__ import annotations

import json
from functools import lru_cache

from .config import KB_DIR

FACTORS = {"temperature_c": "temperature", "annual_rainfall_mm": "rainfall", "ph": "ph"}
STATUSES = ("optimal", "below_optimal", "above_optimal", "below_possible", "above_possible", "na")


@lru_cache(maxsize=None)
def load_ranges() -> dict:
    path = KB_DIR / "ecocrop_ranges.json"
    if not path.exists():
        raise FileNotFoundError(f"Reference ranges not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def status_for(value, r: dict) -> str:
    if value is None:
        return "na"
    if value < r["abs_min"]:
        return "below_possible"
    if value > r["abs_max"]:
        return "above_possible"
    if value < r["opt_min"]:
        return "below_optimal"
    if value > r["opt_max"]:
        return "above_optimal"
    return "optimal"


def check_crop(crop: str, temperature_c=None, annual_rainfall_mm=None, ph=None) -> dict | None:
    """Return per-factor statuses for one crop, or None if the crop has no reference entry."""
    ref = load_ranges()["crops"].get(crop)
    if ref is None:
        return None
    vals = {"temperature_c": temperature_c, "annual_rainfall_mm": annual_rainfall_mm, "ph": ph}
    items = []
    for key, v in vals.items():
        r = ref[key]
        items.append({"factor": key, "value": None if v is None else float(v), "status": status_for(None if v is None else float(v), r),
                      "optimal": [r["opt_min"], r["opt_max"]], "possible": [r["abs_min"], r["abs_max"]]})
    outside = [i["factor"] for i in items if i["status"] in ("below_possible", "above_possible")]
    return {"crop": crop, "items": items, "outside": outside, "ecocrop_name": ref["ecocrop_name"], "mapping_note": ref["mapping_note"]}


def dataset_agreement(df) -> "pandas.DataFrame":
    """Share of each crop's dataset rows inside FAO's possible / optimal ranges (rainfall read as monthly x 12)."""
    import pandas as pd
    rows = []
    for crop, ref in load_ranges()["crops"].items():
        g = df[df["label"] == crop]
        if g.empty:
            continue
        series = {"temperature_c": g["temperature"], "annual_rainfall_mm": g["rainfall"] * 12, "ph": g["ph"]}
        row = {"crop": crop, "n_rows": len(g)}
        for key, s in series.items():
            r = ref[key]
            row[f"{key}_in_possible"] = float(((s >= r["abs_min"]) & (s <= r["abs_max"])).mean())
            row[f"{key}_in_optimal"] = float(((s >= r["opt_min"]) & (s <= r["opt_max"])).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("crop")
