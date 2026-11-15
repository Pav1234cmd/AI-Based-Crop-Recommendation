"""Simplified EcoCrop-style crop suitability from FAO requirement ranges + typical monthly climate.

An INDEPENDENT second engine (it does not use the ML model or the training dataset). For each crop and each possible sowing month:
  * growing period  = EcoCrop cycle length (GMIN days, +1 month unless GMIN == GMAX), as in the Recocrop implementation of EcoCrop
  * temperature     = the WORST month of the cycle against FAO's trapezoid (1 inside optimal, falling to 0 at the possible limits)
  * rainfall        = mean monthly rain of the cycle against monthly thresholds = FAO ANNUAL thresholds / (cycle months + 1)  (Recocrop's rule);
                      a rain DEFICIT can be made up by irrigation (configurable assumption), too much rain cannot
  * soil pH         = trapezoid on pH (only if a pH is known)
  suitability(start) = min(temperature, rainfall, pH);  crop suitability = best start month (annual crops: within the chosen season).
This is a simplified re-implementation, NOT the official Recocrop code, and FAO's values are expert opinion on a coarse climate grid - treat
the 0-1 score as a rough guide and the sowing months as a hint to confirm with local advisers.
"""
from __future__ import annotations

from .climate_service import Climatology
from .config import SEASON_MONTHS
from .ranking import load_crop_traits, load_weights
from .reference_check import load_ranges

LIMIT_NAMES = ("temperature", "rainfall", "ph")


def trapezoid(x: float, amin: float, opmin: float, opmax: float, amax: float) -> float:
    if x <= amin or x >= amax:
        return 0.0
    if opmin <= x <= opmax:
        return 1.0
    if x < opmin:
        return (x - amin) / (opmin - amin) if opmin > amin else 1.0
    return (amax - x) / (amax - opmax) if amax > opmax else 1.0


def duration_months(growing_days: dict) -> int:
    gmin, gmax = growing_days["min"], growing_days["max"]
    days = gmin if gmax == gmin else gmin + 30           # Recocrop: shorter cycle + one month
    return int(max(1, min(12, round(days / 30))))


def _irrigation(cfg: dict) -> dict:
    return cfg.get("suitability", {}).get("irrigation_rain_compensation", {"low": 0.0, "medium": 0.5, "high": 1.0})


def crop_suitability(crop: str, clim: Climatology, ph: float | None = None, water: str = "low", season: str | None = None,
                     perennial: bool = False, cfg: dict | None = None) -> dict | None:
    ref = load_ranges()["crops"].get(crop)
    if ref is None:
        return None
    cfg = cfg or load_weights()
    irr = _irrigation(cfg).get(water, 0.0)
    tol = cfg.get("suitability", {}).get("best_month_tolerance", 0.05)
    dm = duration_months(ref["growing_days"])
    t, r, p = ref["temperature_c"], ref["annual_rainfall_mm"], ref["ph"]
    r_thr = {k: v / (dm + 1) for k, v in r.items()}                      # annual -> monthly (Recocrop rule)
    starts = list(range(1, 13)) if (perennial or season is None) else list(SEASON_MONTHS[season])
    ph_s = 1.0 if ph is None else trapezoid(ph, p["abs_min"], p["opt_min"], p["opt_max"], p["abs_max"])
    per_start = {}
    for s in starts:
        win = [(s - 1 + i) % 12 for i in range(dm)]
        ts = min(trapezoid(clim.temp_c[m], t["abs_min"], t["opt_min"], t["opt_max"], t["abs_max"]) for m in win)
        rain_mean = sum(clim.rain_mm_month[m] for m in win) / dm
        rs = trapezoid(rain_mean, r_thr["abs_min"], r_thr["opt_min"], r_thr["opt_max"], r_thr["abs_max"])
        if rain_mean < r_thr["opt_min"]:
            rs = rs + (1.0 - rs) * irr                                   # irrigation can supply a rain deficit
        scores = {"temperature": ts, "rainfall": rs, "ph": ph_s}
        per_start[s] = {"overall": min(scores.values()), "limiting": min(scores, key=scores.get), **scores}
    best = max(v["overall"] for v in per_start.values())
    best_months = [s for s, v in per_start.items() if v["overall"] >= best - tol] if best > 0 else []
    lim_src = per_start[best_months[0]] if best_months else min(per_start.values(), key=lambda v: v["overall"] * -1)
    return {"crop": crop, "suitability": float(best), "best_start_months": best_months, "limiting": lim_src["limiting"] if best < 0.999 else None,
            "duration_months": dm, "ph_used": ph is not None, "per_start": per_start}


def all_suitability(clim: Climatology, ph: float | None, water: str, season: str, cfg: dict | None = None, traits: dict | None = None) -> dict:
    cfg = cfg or load_weights()
    traits = traits if traits is not None else load_crop_traits()
    out = {}
    for crop in load_ranges()["crops"]:
        res = crop_suitability(crop, clim, ph, water, season, bool(traits.get(crop, {}).get("perennial")), cfg)
        if res:
            res["perennial"] = bool(traits.get(crop, {}).get("perennial"))
            out[crop] = res
    return out


def month_span(months: list[int]) -> list[tuple[int, int]]:
    """Collapse e.g. [6,7,8,11] into [(6, 8), (11, 11)] (handles Dec->Jan wrap)."""
    ms = sorted(set(months))
    if not ms:
        return []
    runs, start, prev = [], ms[0], ms[0]
    for m in ms[1:]:
        if m == prev + 1:
            prev = m
            continue
        runs.append((start, prev)); start = prev = m
    runs.append((start, prev))
    if len(runs) > 1 and runs[0][0] == 1 and runs[-1][1] == 12:         # wrap-around run
        runs = [(runs[-1][0], runs[0][1])] + runs[1:-1]
    return runs
