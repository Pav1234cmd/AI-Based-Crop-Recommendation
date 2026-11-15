"""Merge the two independent methods for the SIMPLE screen:
   (1) machine-learning probability (trained on the Crop Recommendation dataset)   (2) FAO-style suitability (EcoCrop ranges + typical climate)

combined = (w_ml * ML_probability + w_fao * FAO_suitability) / (w_ml + w_fao), then x veto_factor if FAO says the crop is almost impossible.
Both inputs are 0-1 numbers but NOT on the same calibrated scale, so `combined` is only a sorting score - the app never shows it as a probability.
Weights/thresholds live in config/ranking_weights.yaml (configurable domain assumptions). If no FAO score exists (no monthly climate), combined = ML probability.
"""
from __future__ import annotations

from .ranking import load_weights

DEFAULTS = {"ml": 0.5, "fao": 0.5, "veto_below": 0.1, "veto_factor": 0.5, "agreement": {"ml_top_n": 5, "fao_good": 0.6},
            "verdict": {"good_fao": 0.6, "good_ml_rank": 5, "possible_fao": 0.3, "possible_ml_rank": 10,
                        "good_ml_rank_without_fao": 3, "possible_ml_rank_without_fao": 8}}


def _cfg(cfg: dict | None) -> dict:
    c = dict(DEFAULTS)
    c.update((cfg or load_weights()).get("combined", {}))
    return c


def combine_scores(all_ranked: list[dict], fao: dict, cfg: dict | None = None) -> list[dict]:
    c = _cfg(cfg)
    wml, wfao = float(c["ml"]), float(c["fao"])
    if wml < 0 or wfao < 0 or wml + wfao <= 0:
        raise ValueError("combined.ml and combined.fao must be >= 0 and not both 0")
    out = []
    for r in all_ranked:
        f = fao.get(r["crop"])
        suit = None if f is None else f["suitability"]
        score = r["probability"] if suit is None else (wml * r["probability"] + wfao * suit) / (wml + wfao)
        vetoed = suit is not None and suit < c["veto_below"]
        if vetoed:
            score *= c["veto_factor"]
        ml_ok = r["rank"] <= c["agreement"]["ml_top_n"]
        fao_ok = suit is not None and suit >= c["agreement"]["fao_good"]
        out.append({"crop": r["crop"], "ml_rank": r["rank"], "ml_probability": r["probability"], "ml_probability_text": r["probability_text"],
                    "fao_suitability": suit, "combined": float(score), "vetoed": vetoed,
                    "agreement": "both" if ml_ok and fao_ok else "ml" if ml_ok else "fao" if fao_ok else "none",
                    "best_start_months": [] if f is None else f["best_start_months"], "limiting": None if f is None else f["limiting"],
                    "perennial": bool(f and f.get("perennial"))})
    out.sort(key=lambda x: (-round(x["combined"], 12), x["ml_rank"]))
    for i, x in enumerate(out, 1):
        x["combined_rank"] = i
    return out


def verdict_for(entry: dict, cfg: dict | None = None) -> str:
    """'good' / 'possible' / 'poor' for a crop the farmer asked about (plain-language verdict)."""
    c = _cfg(cfg)
    v = c["verdict"]
    suit, rank = entry["fao_suitability"], entry["ml_rank"]
    if suit is not None and suit < c["veto_below"]:          # FAO says the conditions are (almost) impossible for this crop: the ML rank cannot rescue it
        return "poor"
    if suit is None:
        return "good" if rank <= v["good_ml_rank_without_fao"] else "possible" if rank <= v["possible_ml_rank_without_fao"] else "poor"
    if suit >= v["good_fao"] and rank <= v["good_ml_rank"]:
        return "good"
    if suit >= v["possible_fao"] or rank <= v["possible_ml_rank"]:
        return "possible"
    return "poor"
