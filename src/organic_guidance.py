"""Phase 10 - organic farming guidance from a structured, QUALITATIVE knowledge base.

Kept strictly separate from the ML prediction: the ML model decides which crops fit the conditions;
this module only looks up farming guidance for those crops. It never outputs application rates,
ratios or dosages, and its text is general guidance, not an agronomic prescription.
The only data-driven element is `nutrient_context`, which compares the farmer's N/P/K with the quartiles
the TRAINING data shows for that crop (units are undocumented, so no absolute 'low/high' claims).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .config import KB_DIR


class KnowledgeBaseError(Exception):
    pass


def _load(name: str) -> dict:
    path = Path(KB_DIR) / name
    if not path.exists():
        raise KnowledgeBaseError(f"Knowledge-base file missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise KnowledgeBaseError(f"Knowledge-base file {name} is not valid JSON: {exc}") from exc


@lru_cache(maxsize=None)
def organic_farming() -> dict:
    return _load("organic_farming.json")


@lru_cache(maxsize=None)
def organic_fertilizers() -> dict:
    return _load("organic_fertilizers.json")


@lru_cache(maxsize=None)
def organic_methods() -> dict:
    return _load("organic_methods.json")


@lru_cache(maxsize=None)
def garden_guide() -> dict:
    return _load("terrace_garden.json")


@lru_cache(maxsize=None)
def terrace_guide() -> dict:
    return _load("terrace_farming.json")


def get_crop_guidance(crop: str) -> dict | None:
    return organic_farming()["crops"].get(crop)


def get_fertilizer_methods() -> dict:
    return organic_fertilizers()["methods"]


def get_comparison() -> dict:
    return organic_methods()["organic_vs_conventional"]


def get_advantages_limitations() -> dict:
    return organic_methods()["advantages_limitations_of_organic_farming"]


def get_practices() -> dict:
    return organic_methods()["practices"]


def get_conventional_glossary() -> dict:
    return organic_methods()["conventional_fertilizer_glossary"]


def condition_context(crop: str, values: dict, profiles: dict | None) -> dict:
    """Compare the farmer's rainfall / temperature / humidity with the crop's TRAINING-split quartiles and attach the
    crop-specific advice for conditions that are above (or, for rainfall, below) the typical range."""
    g = get_crop_guidance(crop) or {}
    adv = g.get("weather_condition_advice", {})
    prof = (profiles or {}).get(crop)
    out = {"items": []}
    if not prof or not adv:
        out["unavailable"] = "No training-data profile or advice available for this crop."
        return out
    rules = {"rainfall": ("heavy_rainfall", "low_rainfall", "Rainfall"), "temperature": ("high_temperature", None, "Temperature"),
             "humidity": ("high_humidity", None, "Humidity")}
    for feat, (hi_key, lo_key, label) in rules.items():
        v, q = float(values[feat]), prof[feat]
        if v > q["p75"]:
            status, text = "higher than typical", adv.get(hi_key)
        elif v < q["p25"]:
            status, text = "lower than typical", adv.get(lo_key) if lo_key else None
        else:
            status, text = "within typical", None
        out["items"].append({"factor": label, "value": v, "status": status, "typical_range_p25_p75": [round(q["p25"], 1), round(q["p75"], 1)], "advice": text})
    return out


def ph_guidance(ph: float) -> dict:
    m = organic_methods()
    for band in m["ph_bands"]:
        if ph < band["max"]:
            return {"ph": ph, "label": band["label"], "note": band["note"], "caveat": m["ph_band_note"]}
    return {"ph": ph, "label": "unknown", "note": "", "caveat": m["ph_band_note"]}


def nutrient_context(crop: str, values: dict, profiles: dict | None) -> dict:
    """Compare N/P/K with the crop's TRAINING-split quartiles (p25/p75). Returns per-nutrient status
    ('below typical', 'within typical', 'above typical') plus related organic practices."""
    ctx = organic_methods()["nutrient_context"]
    out = {"intro": ctx["intro"], "items": []}
    if any(values.get(n) is None for n in ("N", "P", "K")):
        out["unavailable"] = "N, P, K were not provided."
        return out
    prof = (profiles or {}).get(crop)
    if not prof:
        out["items"] = []
        out["unavailable"] = "No training-data profile available for this crop."
        return out
    for nut in ("N", "P", "K"):
        v, q = float(values[nut]), prof[nut]
        if v < q["p25"]:
            status, tips = "below typical", ctx["low"][nut]
        elif v > q["p75"]:
            status, tips = "above typical", ctx["high"][nut]
        else:
            status, tips = "within typical", []
        out["items"].append({"nutrient": nut, "value": v, "status": status,
                             "typical_range_p25_p75": [round(q["p25"], 1), round(q["p75"], 1)], "related_practices": tips})
    return out


def build_guidance(crop: str, values: dict, profiles: dict | None = None) -> dict:
    g = get_crop_guidance(crop)
    return {"crop": crop, "crop_guidance": g, "ph": ph_guidance(float(values["ph"])) if values.get("ph") is not None else None,
            "nutrient_context": nutrient_context(crop, values, profiles),
            "condition_context": condition_context(crop, values, profiles),
            "disclaimer": organic_farming()["general_disclaimer"], "found": g is not None}
