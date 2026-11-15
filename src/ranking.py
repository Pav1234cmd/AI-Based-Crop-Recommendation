"""Phase 9 - farmer-specific ranking of the ML Top-3 candidates.

    ML model (soil + weather only)  ->  Top-3 candidates  ->  THIS MODULE  ->  final ranked list

The ranking score is a transparent weighted average of component scores in [0, 1]:
    ML suitability, water suitability, season suitability, preference match, land suitability.
It is NOT a probability. Weights and scoring tables live in config/ranking_weights.yaml and are
configurable domain assumptions, not scientific constants. The ML probability is carried through unchanged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import KB_DIR, RANKING_WEIGHTS_PATH, SEASONS

ACRES_PER_HECTARE = 2.47105
WATER_LEVELS_UI = {"Low (rainfed / limited water)": "low", "Medium (some irrigation)": "medium", "High (assured irrigation)": "high"}
COMPONENTS = ["ml_suitability", "water", "season", "preference", "land", "slope"]
LAND_SLOPES = ("flat", "gentle", "steep_terraced", "steep")


class RankingConfigError(Exception):
    pass


@dataclass
class FarmerProfile:
    land_area_ha: float
    water_availability: str            # 'low' | 'medium' | 'high'
    season: str                        # 'kharif' | 'rabi' | 'zaid'
    preferred_crops: list = field(default_factory=list)
    preferred_categories: list = field(default_factory=list)
    land_slope: str = "flat"          # flat | gentle | steep_terraced | steep  (terrace farming support)

    def validate(self, levels=("low", "medium", "high"), slopes=LAND_SLOPES):
        if not isinstance(self.land_area_ha, (int, float)) or not self.land_area_ha > 0:
            raise ValueError("Land area must be a positive number.")
        if self.water_availability not in levels:
            raise ValueError(f"Water availability must be one of {list(levels)}.")
        if self.season not in SEASONS:
            raise ValueError(f"Season must be one of {SEASONS}.")
        if self.land_slope not in slopes:
            raise ValueError(f"Land slope must be one of {list(slopes)}.")


def area_to_hectares(value: float, unit: str) -> float:
    u = unit.lower()
    if u in ("ha", "hectare", "hectares"):
        return float(value)
    if u in ("acre", "acres"):
        return float(value) / ACRES_PER_HECTARE
    raise ValueError("Unit must be 'hectare' or 'acre'.")


def load_weights(path: Path = RANKING_WEIGHTS_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise RankingConfigError(f"Ranking configuration not found at '{path}'.")
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RankingConfigError(f"Ranking configuration is not valid YAML: {exc}") from exc
    try:
        w = cfg["weights"]
        for c in COMPONENTS:
            if c not in w or not isinstance(w[c], (int, float)) or w[c] < 0:
                raise RankingConfigError(f"weights.{c} must be a non-negative number.")
        if sum(w[c] for c in COMPONENTS) <= 0:
            raise RankingConfigError("At least one ranking weight must be > 0.")
        if cfg.get("ml_score_mode", "raw") not in ("raw", "relative_to_best"):
            raise RankingConfigError("ml_score_mode must be 'raw' or 'relative_to_best'.")
        for sect in ("water", "season", "preference", "land", "slope"):
            if sect not in cfg:
                raise RankingConfigError(f"Missing section '{sect}'.")
    except KeyError as exc:
        raise RankingConfigError(f"Missing key in ranking configuration: {exc}") from exc
    return cfg


def load_crop_traits(path: Path | None = None) -> dict:
    path = Path(path) if path else KB_DIR / "crop_traits.json"
    if not path.exists():
        raise RankingConfigError(f"Crop traits file not found at '{path}'.")
    return json.loads(path.read_text(encoding="utf-8"))["crops"]


# ---- component scorers (each returns (score in [0,1] or None if not computable, explanation)) ----------
def _water(trait, farmer, cfg):
    levels = cfg["water"]["levels"]
    need = trait["water_requirement"]
    short = max(0, levels.index(need) - levels.index(farmer.water_availability))
    score = float(cfg["water"]["shortfall_scores"][short])
    return score, f"crop water need '{need}' vs your water '{farmer.water_availability}'", ("water", {"need": need, "have": farmer.water_availability})


def _season(trait, farmer, cfg):
    s = cfg["season"]
    if trait.get("perennial"):
        return float(s["perennial"]), "perennial crop - single-season match not applicable", ("season.perennial", {})
    if farmer.season in trait.get("seasons_primary", []):
        return float(s["primary"]), f"{farmer.season.title()} is a usual season", ("season.primary", {"season": farmer.season})
    if farmer.season in trait.get("seasons_secondary", []):
        return float(s["secondary"]), f"{farmer.season.title()} is a possible season in some regions", ("season.secondary", {"season": farmer.season})
    return float(s["not_suited"]), f"{farmer.season.title()} is not a usual season for this crop", ("season.none", {"season": farmer.season})


def _preference(crop, trait, farmer, cfg):
    p = cfg["preference"]
    if not farmer.preferred_crops and not farmer.preferred_categories:
        return float(p["neutral_when_no_preference"]), "no preference stated (neutral)", ("pref.none", {})
    if crop in farmer.preferred_crops:
        return float(p["preferred_crop"]), "you listed this crop as preferred", ("pref.crop", {})
    if trait.get("category") in farmer.preferred_categories:
        return float(p["preferred_category"]), f"crop type '{trait['category']}' is in your preferences", ("pref.category", {"cat": trait["category"]})
    return float(p["not_preferred"]), "not among your preferences", ("pref.not", {})


def slope_assessment(crop: str, land_slope: str, traits: dict | None = None, cfg: dict | None = None) -> dict:
    """How suitable is this crop for this kind of land? bucket: flat | fine | care | poor | unknown (configurable assumption, see ranking_weights.yaml)."""
    cfg = cfg or load_weights()
    traits = traits if traits is not None else load_crop_traits()
    cls = (traits.get(crop) or {}).get("slope_class")
    if land_slope == "flat":
        return {"score": 1.0, "bucket": "flat", "class": cls}
    if cls is None:
        return {"score": 0.5, "bucket": "unknown", "class": None}
    score = float(cfg["slope"]["scores"][cls][land_slope])
    return {"score": score, "bucket": "fine" if score >= 0.9 else "care" if score >= 0.5 else "poor", "class": cls}


def _slope(crop, trait, farmer, cfg):
    a = slope_assessment(crop, farmer.land_slope, {crop: trait}, cfg)
    if a["bucket"] == "flat":
        return 1.0, "flat land - no slope concern", ("slope.flat", {})
    if a["bucket"] == "unknown":
        return 0.5, "no slope information for this crop - neutral", ("unknown_trait", {})
    return a["score"], f"crop class '{a['class']}' on '{farmer.land_slope}' land", (f"slope.{a['bucket']}", {"land": farmer.land_slope})


def _land(trait, farmer, cfg):
    l = cfg["land"]
    if trait.get("perennial") and farmer.land_area_ha < l["marginal_max_hectares"]:
        return float(l["perennial_on_marginal"]), "multi-year crop on a very small holding", ("land.small", {})
    return float(l["default"]), "no land-size concern assumed", ("land.ok", {})


def rank_candidates(candidates: list[dict], farmer: FarmerProfile, traits: dict | None = None, cfg: dict | None = None) -> list[dict]:
    """candidates: output of CropRecommender.predict_top_k (dicts with 'crop', 'probability', 'rank')."""
    cfg = cfg or load_weights()
    traits = traits if traits is not None else load_crop_traits()
    farmer.validate(tuple(cfg["water"]["levels"]), tuple(cfg["slope"]["levels"]))
    if not candidates:
        raise ValueError("No candidate crops to rank.")
    w = {c: float(cfg["weights"][c]) for c in COMPONENTS}
    wsum = sum(w.values())
    best_p = max(c["probability"] for c in candidates) or 1.0
    out = []
    for cand in candidates:
        crop = cand["crop"]
        trait = traits.get(crop)
        ml = cand["probability"] if cfg.get("ml_score_mode", "raw") == "raw" else cand["probability"] / best_p
        raw_mode = cfg.get("ml_score_mode", "raw") == "raw"
        comps = {"ml_suitability": (ml, (f"calibrated model probability {cand['probability']:.4f}" if raw_mode
                                         else f"probability relative to best candidate ({cand['probability']:.4f}/{best_p:.4f})"),
                                    ("ml.raw", {"p": f"{cand['probability']:.4f}"}) if raw_mode
                                    else ("ml.relative", {"p": f"{cand['probability']:.4f}", "best": f"{best_p:.4f}"}))}
        if trait is None:
            for c in ("water", "season", "preference", "land", "slope"):
                comps[c] = (0.5, "no crop-trait entry found - neutral", ("unknown_trait", {}))
        else:
            comps["water"], comps["season"] = _water(trait, farmer, cfg), _season(trait, farmer, cfg)
            comps["preference"], comps["land"] = _preference(crop, trait, farmer, cfg), _land(trait, farmer, cfg)
            comps["slope"] = _slope(crop, trait, farmer, cfg)
        final = sum(w[c] * comps[c][0] for c in COMPONENTS) / wsum
        out.append({"crop": crop, "ml_rank": cand["rank"], "ml_probability": cand["probability"],
                    "farmer_fit_score": final,
                    "components": {c: {"score": comps[c][0], "weight": w[c] / wsum, "why": comps[c][1],
                                           "reason": {"key": comps[c][2][0], "params": comps[c][2][1]}} for c in COMPONENTS}})
    out.sort(key=lambda r: (-round(r["farmer_fit_score"], 12), r["ml_rank"]))
    for i, r in enumerate(out, 1):
        r["final_rank"] = i
        r["changed_vs_ml"] = r["final_rank"] != r["ml_rank"]
    return out
