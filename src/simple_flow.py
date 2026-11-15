"""Logic behind the SIMPLE farmer screen (no Streamlit code here, so it can be tested).

    place -> NASA POWER typical monthly climate -> season values -> ML model (soil optional) + FAO-style suitability
          -> combined sorting score -> farmer adjustments (season, water, land) -> top 3 crops + sowing months + verdicts

Fallbacks, all with REAL data only (never invented): NASA POWER -> Open-Meteo current weather + rainfall history (no monthly climate, so
no FAO score / sowing months) -> the farmer types temperature, humidity and rainfall. Every failure raises a readable error.
"""
from __future__ import annotations

from datetime import date

from . import config as C
from .climate_service import Climatology, get_climatology, season_values
from .combine import combine_scores, verdict_for
from .ranking import FarmerProfile, load_crop_traits, load_weights, rank_candidates, slope_assessment
from .suitability import all_suitability
from .weather_service import (WeatherError, get_current_weather_openmeteo, get_rainfall_climatology, months_for)


def default_season(today: date | None = None) -> str:
    m = (today or date.today()).month
    return next(s for s, months in C.SEASON_MONTHS.items() if m in months)


def get_weather_for_season(lat: float, lon: float, season: str, session=None) -> dict:
    """Typical weather of the season for this place. Returns {values, clim, source, approximate, annual_rain_mm}."""
    try:
        clim = get_climatology(lat, lon, session=session)
        sv = season_values(clim, season)
        return {"values": {k: sv[k] for k in ("temperature", "humidity", "rainfall")}, "clim": clim, "source": clim.source,
                "approximate": False, "annual_rain_mm": sv["annual_rain_mm"]}
    except WeatherError as first:
        try:                                                      # fallback: real current reading + real rainfall history (no monthly series)
            cur = get_current_weather_openmeteo(lat, lon, session=session)
            rain = get_rainfall_climatology(lat, lon, months_for(season), session=session)
            return {"values": {"temperature": round(cur.temperature_c, 1), "humidity": round(cur.humidity_pct, 1), "rainfall": rain.mean_monthly_mm},
                    "clim": None, "source": "Open-Meteo (current temperature/humidity + rainfall history)", "approximate": True,
                    "annual_rain_mm": rain.annual_total_mm}
        except WeatherError as second:
            raise WeatherError(f"{first} | fallback also failed: {second}") from second


def _num(v):
    return None if v is None or (isinstance(v, str) and not v.strip()) else float(v)


def build_simple_result(weather: dict, soil: dict, season: str, water: str, area_ha: float, my_crop: str | None, rec_set,
                        traits: dict | None = None, cfg: dict | None = None, top_n_show: int = 3, land_slope: str = "flat") -> dict:
    """weather = output of get_weather_for_season (or manual values with clim=None); soil = {N,P,K,ph} (any may be None)."""
    cfg = cfg or load_weights()
    traits = traits if traits is not None else load_crop_traits()
    values = {**weather["values"], **{k: _num(soil.get(k)) for k in ("N", "P", "K", "ph")}}
    res = rec_set.recommend(values)                                   # picks full / partial / weather-only model automatically
    ph = values.get("ph")
    clim: Climatology | None = weather.get("clim")
    fao = all_suitability(clim, ph, water, season, cfg, traits) if clim is not None else {}
    combined = combine_scores(res["all_ranked"], fao, cfg)
    by_crop = {x["crop"]: x for x in combined}

    cands = [{"rank": x["combined_rank"], "crop": x["crop"], "probability": x["combined"]} for x in combined[:5]]
    farmer = FarmerProfile(area_ha, water, season, [], [], land_slope)
    ranked = rank_candidates(cands, farmer, traits, cfg)[:top_n_show]
    items = []
    for r in ranked:
        e = dict(by_crop[r["crop"]])
        e.update({"final_rank": r["final_rank"], "fit": r["farmer_fit_score"], "stars": max(1, min(5, round(r["farmer_fit_score"] * 5))),
                  "water_need": traits.get(r["crop"], {}).get("water_requirement"), "components": r["components"],
                  "slope": slope_assessment(r["crop"], land_slope, traits, cfg)})
        items.append(e)
    asked = None
    if my_crop:
        a = dict(by_crop[my_crop]); a["verdict"] = verdict_for(a, cfg)
        a["water_need"] = traits.get(my_crop, {}).get("water_requirement")
        a["slope"] = slope_assessment(my_crop, land_slope, traits, cfg)
        asked = a
    return {"items": items, "asked": asked, "variant": res["variant"], "ignored": res.get("ignored", []), "mode_metrics": res["mode_metrics"],
            "weather": {k: weather[k] for k in ("values", "source", "approximate", "annual_rain_mm")}, "has_fao": clim is not None,
            "values": values, "season": season, "water": water, "land_slope": land_slope, "all_combined": combined}
