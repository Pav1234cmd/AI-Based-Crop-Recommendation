"""Typical (climatological) monthly weather for a location - NASA POWER, no API key needed.

Why this matters: crop suitability depends on *typical* seasonal temperature, humidity and rainfall, not on today's reading.
NASA POWER's "climatology" service returns 20-year monthly means (2001-2020, agroclimatology community, MERRA-2 based, ~50 km grid).
  endpoint : https://power.larc.nasa.gov/api/temporal/climatology/point
  returns  : properties.parameter.<PARAM>.{JAN..DEC, ANN};  -999 = missing value
  T2M = temperature at 2 m (deg C), RH2M = relative humidity at 2 m (%), PRECTOTCORR = corrected precipitation (mm/DAY, converted here to mm/month)

Limits (stated in the app): coarse grid (local hills/valleys are smoothed), reanalysis not station data. No random/fake fallback:
on failure a readable error is raised and the caller falls back to other real sources or to manual entry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import SEASON_MONTHS
from .http_utils import HTTPFailure, get_json
from .location_service import validate_coordinates
from .weather_service import WeatherDataMissingError, WeatherServiceError

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/climatology/point"
MONTH_KEYS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
DAYS_IN_MONTH = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
SOURCE = "NASA POWER climatology (AG community, 2001-2020 monthly means)"


class ClimateServiceError(WeatherServiceError):
    pass


class ClimateDataMissingError(WeatherDataMissingError):
    pass


@dataclass(frozen=True)
class Climatology:
    temp_c: tuple          # 12 monthly mean temperatures, index 0 = January
    humidity_pct: tuple    # 12 monthly mean relative humidity
    rain_mm_month: tuple   # 12 monthly rainfall totals (mm)
    source: str = SOURCE

    @property
    def annual_rain_mm(self) -> float:
        return float(sum(self.rain_mm_month))


def _series(parameter: dict, name: str, lo: float, hi: float) -> list[float]:
    block = parameter.get(name)
    if not isinstance(block, dict):
        raise ClimateDataMissingError(f"NASA POWER did not return '{name}' for this location.")
    out = []
    for key in MONTH_KEYS:
        v = block.get(key)
        if not isinstance(v, (int, float)) or v <= -900 or math.isnan(v) or not lo <= v <= hi:
            raise ClimateDataMissingError(f"NASA POWER has no valid '{name}' value for {key} at this location.")
        out.append(float(v))
    return out


def parse_climatology(body: dict) -> Climatology:
    try:
        parameter = body["properties"]["parameter"]
    except (KeyError, TypeError):
        raise ClimateDataMissingError("NASA POWER returned an unexpected response format.") from None
    temp = _series(parameter, "T2M", -60, 60)
    rh = _series(parameter, "RH2M", 0, 100)
    rain_day = _series(parameter, "PRECTOTCORR", 0, 200)
    return Climatology(tuple(temp), tuple(rh), tuple(round(r * d, 1) for r, d in zip(rain_day, DAYS_IN_MONTH)))


def get_climatology(lat: float, lon: float, session=None, timeout: float = 30, attempts: int = 2) -> Climatology:
    lat, lon = validate_coordinates(lat, lon)
    params = {"parameters": "T2M,RH2M,PRECTOTCORR", "community": "AG", "latitude": lat, "longitude": lon, "format": "JSON"}
    last = None
    for attempt in range(1, attempts + 1):
        try:
            return parse_climatology(get_json(NASA_POWER_URL, params, timeout=timeout, session=session))
        except HTTPFailure as exc:
            last = exc
            if exc.kind in ("timeout", "network") or (exc.kind == "http_status" and (exc.status or 0) >= 500):
                continue
            break
    raise ClimateServiceError(f"The climate service (NASA POWER) did not respond: {last}") from last


def season_values(clim: Climatology, season: str) -> dict:
    """Typical values for a crop season, in the same conventions the ML models were trained with:
    temperature/humidity = mean over the season's months, rainfall = mean MONTHLY mm over those months."""
    months = [m - 1 for m in SEASON_MONTHS[season]]
    n = len(months)
    return {"temperature": round(sum(clim.temp_c[m] for m in months) / n, 1),
            "humidity": round(sum(clim.humidity_pct[m] for m in months) / n, 1),
            "rainfall": round(sum(clim.rain_mm_month[m] for m in months) / n, 1),
            "annual_rain_mm": round(clim.annual_rain_mm, 0)}
