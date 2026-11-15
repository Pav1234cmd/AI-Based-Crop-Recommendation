"""Phase 6 - location input. Three methods, all producing a validated latitude/longitude:

  A. browser GPS            (parse_gps_result  - the browser component is called from app.py)
  B. manual lat/long        (from_manual_coordinates)
  C. manual location name   (geocode  - Open-Meteo Geocoding API, no API key needed)

Nothing here ever returns 0,0 (or any default) as if it were a real location: every failure raises a
LocationError subclass with a readable message.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .http_utils import HTTPFailure, get_json

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

# Approximate bounding box of India (includes some neighbouring territory) - used ONLY to show a
# notice, never to block a location: the system is India-first but technically accepts any coordinates.
INDIA_BBOX = {"lat_min": 6.5, "lat_max": 37.5, "lon_min": 68.0, "lon_max": 97.5}


class LocationError(Exception):
    """Base class; str(exc) is safe to show to the farmer."""


class InvalidCoordinatesError(LocationError):
    pass


class GPSUnavailableError(LocationError):
    pass


class GeocodingError(LocationError):
    """Service failure (timeout, network, HTTP error)."""


class LocationNotFoundError(LocationError):
    pass


@dataclass(frozen=True)
class Location:
    latitude: float
    longitude: float
    label: str
    source: str                  # 'gps' | 'manual_coordinates' | 'geocoded'
    country: str | None = None
    admin1: str | None = None    # state / region
    admin2: str | None = None    # district
    accuracy_m: float | None = None

    @property
    def in_india(self) -> bool:
        return is_in_india(self.latitude, self.longitude)

    def region_notice(self) -> str | None:
        if self.in_india:
            return None
        return ("This location appears to be outside India. The system is designed primarily for India "
                "(Indian seasons: Kharif / Rabi / Zaid; crop traits are India-oriented), so interpret results with caution.")


def is_in_india(lat: float, lon: float) -> bool:
    b = INDIA_BBOX
    return b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]


def validate_coordinates(lat, lon) -> tuple[float, float]:
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        raise InvalidCoordinatesError("Latitude and longitude must be numbers (e.g. 18.52 and 73.86).") from None
    if any(math.isnan(v) or math.isinf(v) for v in (lat_f, lon_f)):
        raise InvalidCoordinatesError("Latitude and longitude must be finite numbers.")
    if not -90 <= lat_f <= 90:
        raise InvalidCoordinatesError(f"Latitude {lat_f:g} is out of range (-90 to 90).")
    if not -180 <= lon_f <= 180:
        raise InvalidCoordinatesError(f"Longitude {lon_f:g} is out of range (-180 to 180).")
    if lat_f == 0 and lon_f == 0:
        raise InvalidCoordinatesError("0, 0 is a placeholder position in the ocean, not a farm location. Please enter real coordinates.")
    return lat_f, lon_f


# ---- Method A: GPS ----------------------------------------------------------------------------
def parse_gps_result(result: dict | None) -> Location:
    """`result` is the dict returned by the browser geolocation component."""
    if not result or result.get("latitude") is None or result.get("longitude") is None:
        raise GPSUnavailableError(
            "GPS location is not available. Allow location access in your browser (the page must be opened via "
            "localhost or HTTPS), or use manual coordinates / a location name instead.")
    try:
        lat, lon = validate_coordinates(result["latitude"], result["longitude"])
    except InvalidCoordinatesError as exc:
        raise GPSUnavailableError(f"The browser returned an unusable position ({exc}).") from exc
    acc = result.get("accuracy")
    return Location(lat, lon, f"GPS position ({lat:.4f}, {lon:.4f})", "gps",
                    accuracy_m=float(acc) if isinstance(acc, (int, float)) else None)


# ---- Method B: manual coordinates --------------------------------------------------------------
def from_manual_coordinates(lat, lon) -> Location:
    la, lo = validate_coordinates(lat, lon)
    return Location(la, lo, f"Manual coordinates ({la:.4f}, {lo:.4f})", "manual_coordinates")


# ---- Method C: location name -> coordinates ------------------------------------------------------
def _label(r: dict) -> str:
    parts = [r.get("name"), r.get("admin2"), r.get("admin1"), r.get("country")]
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p); out.append(p)
    return ", ".join(out)


def _score(result: dict, extra_tokens: list[str]) -> tuple[int, float]:
    haystack = " ".join(str(result.get(k, "")).lower() for k in ("admin1", "admin2", "admin3", "admin4", "country"))
    matches = sum(1 for t in extra_tokens if t and t in haystack)
    return matches, float(result.get("population") or 0)


def geocode(query: str, restrict_to_india: bool = True, max_results: int = 5, session=None, timeout: float = 10) -> list[Location]:
    """Convert 'Village, District, State' (any subset) to candidate Locations, best match first.

    The first comma-separated part is searched; remaining parts re-rank results by matching the
    returned district/state names. Raises LocationNotFoundError / GeocodingError (never returns [])."""
    if not query or not query.strip():
        raise LocationNotFoundError("Please type a location name (e.g. 'Baramati, Pune, Maharashtra').")
    tokens = [t.strip().lower() for t in query.split(",") if t.strip()]
    params = {"name": tokens[0] if len(tokens[0]) >= 2 else query.strip(), "count": 20, "language": "en", "format": "json"}
    if restrict_to_india:
        params["countryCode"] = "IN"
    try:
        body = get_json(GEOCODING_URL, params, timeout=timeout, session=session)
    except HTTPFailure as exc:
        raise GeocodingError(f"Location search failed: {exc} You can enter latitude/longitude manually instead.") from exc

    results = body.get("results") or []
    if not results:
        where = " in India" if restrict_to_india else ""
        raise LocationNotFoundError(
            f"No place named '{query.strip()}' was found{where}. Check the spelling, try a nearby town or district, "
            "untick 'Restrict search to India', or enter latitude/longitude manually.")
    results.sort(key=lambda r: _score(r, tokens[1:]), reverse=True)
    out = []
    for r in results[:max_results]:
        try:
            lat, lon = validate_coordinates(r.get("latitude"), r.get("longitude"))
        except InvalidCoordinatesError:
            continue
        out.append(Location(lat, lon, _label(r), "geocoded", country=r.get("country"),
                            admin1=r.get("admin1"), admin2=r.get("admin2")))
    if not out:
        raise LocationNotFoundError("The location service returned results without usable coordinates.")
    return out
