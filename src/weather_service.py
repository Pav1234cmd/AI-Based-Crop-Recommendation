"""Phase 7 - weather and rainfall.

  * Temperature + humidity : OpenWeatherMap *current* weather (needs OPENWEATHER_API_KEY in the environment).
  * Rainfall               : Open-Meteo Historical Weather API (no key) -> climatological MONTHLY rainfall.

RAINFALL CONVENTION (important - see README):
  The Crop Recommendation dataset does not document how its `rainfall` column was measured (values span
  ~20-299 mm). We therefore define the project's convention explicitly:

      rainfall = mean monthly precipitation total (mm/month), averaged over the selected calendar window
                 (a season's months, or all 12 months) and over the last N complete years.

  Current/hourly rainfall is NOT equivalent to the dataset's rainfall and is never used. This convention
  is an assumption; the farmer can always override the value manually.

Likewise, OpenWeatherMap temperature/humidity are instantaneous readings, whereas crop suitability
depends on typical growing-season conditions - the UI says so and allows manual override.

There is NO random or synthetic fallback anywhere in this module: on failure an exception with a clear
message is raised and the app asks for manual values.
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone

from .config import SEASON_MONTHS
from .http_utils import HTTPFailure, get_json
from .location_service import validate_coordinates

OWM_URL = "https://api.openweathermap.org/data/2.5/weather"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
API_KEY_ENV = "OPENWEATHER_API_KEY"

RAINFALL_CONVENTION = (
    "Project rainfall convention: mean monthly precipitation total (mm per month), averaged over the selected "
    "calendar window and the last {years} complete years (Open-Meteo Historical Weather API). The training dataset's "
    "own rainfall definition is undocumented, so this is an assumption - please override the value if you have a "
    "better local figure. Current/hourly rainfall is not used because it is not equivalent."
)


class WeatherError(Exception):
    """Base class; str(exc) is safe to show to the farmer."""


class MissingAPIKeyError(WeatherError):
    pass


class WeatherServiceError(WeatherError):
    """Timeout, network failure, HTTP error, invalid key, rate limit..."""


class WeatherDataMissingError(WeatherError):
    """The service answered but the needed values were absent / insufficient."""


@dataclass(frozen=True)
class CurrentWeather:
    temperature_c: float
    humidity_pct: float
    observed_at_utc: str | None
    place_name: str | None
    source: str = "OpenWeatherMap current weather"
    note: str = ("Instantaneous reading - it may differ from the typical growing-season temperature/humidity. "
                 "Override it below if you know better values.")


@dataclass(frozen=True)
class RainfallClimatology:
    mean_monthly_mm: float
    months: tuple
    years: tuple
    month_samples_used: int
    month_samples_expected: int
    source: str
    convention: str
    annual_total_mm: float | None = None     # mean yearly total over complete years (used only for the FAO reference check)


def get_api_key(env: dict | None = None) -> str:
    key = (env if env is not None else os.environ).get(API_KEY_ENV, "").strip()
    if not key or key.lower().startswith("your_"):
        raise MissingAPIKeyError(
            f"OpenWeatherMap API key not configured. Set {API_KEY_ENV} in your .env file (see .env.example), "
            "or enter temperature and humidity manually.")
    return key


def get_current_weather(lat: float, lon: float, api_key: str | None = None, session=None, timeout: float = 10) -> CurrentWeather:
    lat, lon = validate_coordinates(lat, lon)
    key = api_key if api_key is not None else get_api_key()
    if not key:
        raise MissingAPIKeyError(f"OpenWeatherMap API key is empty. Set {API_KEY_ENV} or enter values manually.")
    try:
        body = get_json(OWM_URL, {"lat": lat, "lon": lon, "appid": key, "units": "metric"}, timeout=timeout, session=session)
    except HTTPFailure as exc:
        if exc.kind == "http_status" and exc.status == 401:
            raise WeatherServiceError("OpenWeatherMap rejected the API key (invalid or not yet activated - new keys can take a while to activate).") from exc
        if exc.kind == "http_status" and exc.status == 429:
            raise WeatherServiceError("OpenWeatherMap rate limit reached. Try again later or enter values manually.") from exc
        raise WeatherServiceError(f"Weather request failed: {exc}") from exc
    main = body.get("main") or {}
    temp, hum = main.get("temp"), main.get("humidity")
    if not isinstance(temp, (int, float)) or not isinstance(hum, (int, float)):
        raise WeatherDataMissingError("OpenWeatherMap did not return temperature and humidity for this location. Please enter them manually.")
    dt = body.get("dt")
    observed = datetime.fromtimestamp(dt, tz=timezone.utc).isoformat(timespec="minutes") if isinstance(dt, (int, float)) else None
    return CurrentWeather(float(temp), float(hum), observed, body.get("name") or None)


def get_current_weather_openmeteo(lat: float, lon: float, session=None, timeout: float = 15) -> CurrentWeather:
    """Keyless current temperature/humidity from Open-Meteo (used when no OpenWeatherMap key is available)."""
    lat, lon = validate_coordinates(lat, lon)
    params = {"latitude": lat, "longitude": lon, "current": "temperature_2m,relative_humidity_2m", "timezone": "UTC"}
    try:
        body = get_json(OPEN_METEO_FORECAST_URL, params, timeout=timeout, session=session)
    except HTTPFailure as exc:
        raise WeatherServiceError(f"Open-Meteo weather request failed: {exc}") from exc
    cur = body.get("current") or {}
    temp, hum = cur.get("temperature_2m"), cur.get("relative_humidity_2m")
    if not isinstance(temp, (int, float)) or not isinstance(hum, (int, float)):
        raise WeatherDataMissingError("Open-Meteo did not return temperature and humidity for this location.")
    return CurrentWeather(float(temp), float(hum), (cur.get("time") or None), None, source="Open-Meteo current weather (no API key needed)")


def get_current_weather_auto(lat: float, lon: float, api_key: str | None = None, session=None, timeout: float = 10):
    """Use OpenWeatherMap when a key is available; otherwise (or if it fails) use Open-Meteo.
    Returns (CurrentWeather, [notes]). Raises WeatherServiceError only if every source fails.
    The data are always real readings - never invented."""
    notes: list[str] = []
    key = (api_key or "").strip()
    if not key:
        try:
            key = get_api_key()
        except MissingAPIKeyError:
            key = ""
    if key:
        try:
            return get_current_weather(lat, lon, api_key=key, session=session, timeout=timeout), notes
        except WeatherError as exc:
            notes.append(f"OpenWeatherMap unavailable ({exc}) - used Open-Meteo instead.")
    else:
        notes.append("No OpenWeatherMap key set - used Open-Meteo (free, no key). Add a key in the sidebar or .env to use OpenWeatherMap.")
    try:
        return get_current_weather_openmeteo(lat, lon, session=session, timeout=timeout), notes
    except WeatherError as exc:
        raise WeatherServiceError(" ".join(notes + [str(exc)])) from exc


def months_for(window: str) -> list[int]:
    """window: a season name ('kharif'/'rabi'/'zaid') or 'year' for all 12 months."""
    w = window.lower()
    if w == "year":
        return list(range(1, 13))
    if w in SEASON_MONTHS:
        return list(SEASON_MONTHS[w])
    raise ValueError(f"Unknown window '{window}'. Use one of {list(SEASON_MONTHS) + ['year']}.")


def get_rainfall_climatology(lat: float, lon: float, months: list[int], years: int = 5, session=None,
                             timeout: float = 20, today: date | None = None) -> RainfallClimatology:
    lat, lon = validate_coordinates(lat, lon)
    if not months or any(m not in range(1, 13) for m in months):
        raise ValueError("months must be a non-empty list of month numbers 1-12.")
    today = today or date.today()
    end_year = today.year - 1                      # last COMPLETE calendar year
    start_year = end_year - years + 1
    params = {"latitude": lat, "longitude": lon, "start_date": f"{start_year}-01-01", "end_date": f"{end_year}-12-31",
              "daily": "precipitation_sum", "timezone": "UTC"}
    try:
        body = get_json(OPEN_METEO_ARCHIVE_URL, params, timeout=timeout, session=session)
    except HTTPFailure as exc:
        raise WeatherServiceError(f"Rainfall climatology request failed: {exc} Please enter rainfall manually.") from exc

    daily = body.get("daily") or {}
    times, precip = daily.get("time"), daily.get("precipitation_sum")
    if not times or not precip or len(times) != len(precip):
        raise WeatherDataMissingError("Open-Meteo returned no rainfall data for this location. Please enter rainfall manually.")

    totals, counts, missing = defaultdict(float), defaultdict(int), defaultdict(int)
    for t, p in zip(times, precip):
        y, m = int(t[:4]), int(t[5:7])
        if m not in months:
            continue
        if p is None:
            missing[(y, m)] += 1
        else:
            totals[(y, m)] += float(p); counts[(y, m)] += 1
    expected = years * len(months)
    complete = [k for k in totals if missing[k] == 0 and counts[k] >= 28]   # only fully observed months
    if len(complete) < max(1, expected // 2):
        raise WeatherDataMissingError(
            f"Only {len(complete)} of {expected} month-samples had complete rainfall data; not enough to compute a reliable "
            "average. Please enter rainfall manually.")
    mean_mm = sum(totals[k] for k in complete) / len(complete)
    # annual totals from the same daily series: only calendar years with (almost) every day observed
    yr_sum, yr_cnt = defaultdict(float), defaultdict(int)
    for t, p in zip(times, precip):
        if p is not None:
            yr_sum[int(t[:4])] += float(p); yr_cnt[int(t[:4])] += 1
    full_years = [y for y in yr_sum if yr_cnt[y] >= 360]
    annual = round(sum(yr_sum[y] for y in full_years) / len(full_years), 0) if len(full_years) >= 3 else None
    return RainfallClimatology(
        mean_monthly_mm=round(mean_mm, 1), months=tuple(sorted(months)), years=(start_year, end_year),
        month_samples_used=len(complete), month_samples_expected=expected,
        source="Open-Meteo Historical Weather API (reanalysis-based)", convention=RAINFALL_CONVENTION.format(years=years), annual_total_mm=annual)
