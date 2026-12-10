"""Phase 8 - soil information.

AUTOMATIC (ISRIC SoilGrids 2.0 REST API, ~250 m resolution, modelled global prediction):
  * pH (water)         -> may be used as the model's pH input (farmer can override)
  * total nitrogen     -> CONTEXT ONLY. SoilGrids reports total N in g/kg; the crop model's N is a different,
                          undocumented-unit quantity in the training dataset. No conversion is established,
                          so SoilGrids nitrogen is NEVER fed to the model and NEVER labelled as 'N'.
  * P and K            -> NOT provided by SoilGrids. They must be entered manually.

MANUAL: N, P, K, pH (validated). Units of N/P/K are deliberately not asserted (see NPK_UNIT_NOTE).

Citation: Poggio et al. (2021) SoilGrids 2.0: producing soil information for the globe with quantified spatial
uncertainty, SOIL 7, 217-240. Data policy: https://www.isric.org/about/data-policy
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .http_utils import HTTPFailure, get_json
from .location_service import validate_coordinates

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
DEPTHS = ["0-5cm", "5-15cm", "15-30cm"]
SOILGRIDS_CITATION = ("Poggio, L. et al. (2021) SoilGrids 2.0: producing soil information for the globe with quantified "
                      "spatial uncertainty. SOIL 7, 217-240. Data: ISRIC - World Soil Information (https://www.isric.org).")

NPK_UNIT_NOTE = ("Units of N, P and K in the training dataset are not established by the source available during "
                 "development, so no unit is shown and no conversion is attempted. Soil-test reports (kg/ha, ppm, ...) "
                 "may therefore not be directly comparable - treat the result as indicative, not as a fertiliser prescription.")


class SoilError(Exception):
    """Base class; str(exc) is safe to show to the farmer."""


class SoilServiceError(SoilError):
    """SoilGrids unreachable / timeout / HTTP error / rate limit."""


class SoilDataUnavailableError(SoilError):
    """SoilGrids answered but has no usable value for this point (water body, built-up area, ice...)."""


class SoilInputError(SoilError, ValueError):
    """Invalid manual soil values."""


@dataclass(frozen=True)
class SoilGridsInfo:
    ph: float | None
    ph_note: str
    nitrogen_total: float | None          # CONTEXT ONLY
    nitrogen_units: str | None
    nitrogen_note: str
    depth_note: str
    source: str = "ISRIC SoilGrids 2.0"
    citation: str = SOILGRIDS_CITATION
    p_k_note: str = "SoilGrids does not provide phosphorus or potassium - enter P and K manually."


@dataclass(frozen=True)
class SoilValues:
    N: float
    P: float
    K: float
    ph: float


def _layer(layers: list[dict], name: str) -> dict | None:
    return next((l for l in layers if l.get("name") == name), None)


def _weighted_mean(layer: dict, what: str) -> tuple[float | None, str | None]:
    """Thickness-weighted mean of the 'mean' value over the returned depth layers, after dividing by the
    d_factor *reported by the service*; also returns the target unit string."""
    um = layer.get("unit_measure") or {}
    d = um.get("d_factor")
    if not isinstance(d, (int, float)) or d == 0:
        raise SoilDataUnavailableError(f"SoilGrids response for {what} has no conversion factor (unexpected format); refusing to guess units.")
    num = den = 0.0
    for dep in layer.get("depths", []):
        v = (dep.get("values") or {}).get("mean")
        rng = dep.get("range") or {}
        thick = (rng.get("bottom_depth") or 0) - (rng.get("top_depth") or 0)
        if isinstance(v, (int, float)) and thick > 0:
            num += (v / d) * thick; den += thick
    return (num / den if den else None), um.get("target_units")


def _query(lat, lon, prop: str, session, timeout: float, attempts: int, retry_wait: float) -> dict:
    """One SoilGrids request for ONE property (small requests are faster and fail less often than combined ones).
    Retries on timeout / network / 5xx / 429; raises SoilServiceError with an actionable message otherwise."""
    params = {"lat": lat, "lon": lon, "property": [prop], "depth": DEPTHS, "value": "mean"}
    for attempt in range(1, attempts + 1):
        try:
            return get_json(SOILGRIDS_URL, params, timeout=timeout, session=session, retries=0)  # retried here
        except HTTPFailure as exc:
            retryable = exc.kind in ("timeout", "network") or (exc.kind == "http_status" and ((exc.status or 0) >= 500 or exc.status == 429))
            if retryable and attempt < attempts:
                time.sleep(retry_wait)
                continue
            extra = " (SoilGrids is a free service and is often slow, unavailable or rate-limited - this is not a problem with your inputs)" if exc.kind != "bad_json" else ""
            raise SoilServiceError(f"SoilGrids request failed after {attempt} attempt(s): {exc}{extra}. You can continue by typing the soil values manually.") from exc
    raise SoilServiceError("SoilGrids request failed.")   # unreachable, keeps type checkers happy


def get_soilgrids_info(lat: float, lon: float, session=None, timeout: float = 45, attempts: int = 2, retry_wait: float = 2.0,
                       include_nitrogen: bool = True) -> SoilGridsInfo:
    """pH is requested first and on its own - it is the only value that can feed the model. The nitrogen request
    (context only) is optional: if it fails, the pH result is still returned."""
    lat, lon = validate_coordinates(lat, lon)
    body = _query(lat, lon, "phh2o", session, timeout, attempts, retry_wait)
    ph_layer = _layer((body.get("properties") or {}).get("layers") or [], "phh2o")
    n_layer = _layer((body.get("properties") or {}).get("layers") or [], "nitrogen")   # present only if the service bundled it
    ph = n_tot = n_units = None
    if ph_layer:
        ph, _ = _weighted_mean(ph_layer, "pH")
    if include_nitrogen and not n_layer:
        try:
            nbody = _query(lat, lon, "nitrogen", session, min(timeout, 20), 1, retry_wait)
            n_layer = _layer((nbody.get("properties") or {}).get("layers") or [], "nitrogen")
        except SoilError:
            n_layer = None                      # context-only value: silently skip when unavailable
    if n_layer:
        try:
            n_tot, n_units = _weighted_mean(n_layer, "nitrogen")
        except SoilError:
            n_tot = n_units = None
    if ph is None and n_tot is None:
        raise SoilDataUnavailableError("SoilGrids has no soil data for this exact point (for example water, built-up land or ice). "
                                       "Try a nearby farm location or enter soil values manually.")
    if ph is not None and not 0 <= ph <= 14:
        raise SoilDataUnavailableError(f"SoilGrids returned an implausible pH ({ph:.1f}); please enter pH manually.")
    return SoilGridsInfo(
        ph=round(ph, 2) if ph is not None else None,
        ph_note="Modelled estimate of pH in water, depth-weighted over 0-30 cm (thickness-weighted mean of pH values, an approximation because pH is logarithmic). Field or lab measurement is more reliable.",
        nitrogen_total=round(n_tot, 3) if n_tot is not None else None,
        nitrogen_units=n_units or ("g/kg" if n_tot is not None else None),
        nitrogen_note="Total soil nitrogen from SoilGrids - shown for context only. It is NOT the 'N' value used by the crop model and no conversion between them is established.",
        depth_note="0-30 cm (layers 0-5, 5-15, 15-30 cm), mean prediction",
    )


def validate_manual_soil(n, p, k, ph) -> SoilValues:
    """Validate farmer-entered soil values. Raises SoilInputError (readable) on any problem."""
    errs, vals = [], {}
    for name, raw in (("N", n), ("P", p), ("K", k), ("pH", ph)):
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            errs.append(f"{name} is missing.")
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errs.append(f"{name} must be a number (got {raw!r}).")
            continue
        if math.isnan(v) or math.isinf(v):
            errs.append(f"{name} must be a finite number.")
            continue
        vals[name] = v
    if not errs:
        for name in ("N", "P", "K"):
            if vals[name] < 0:
                errs.append(f"{name} cannot be negative.")
        if not 0 <= vals["pH"] <= 14:
            errs.append("Soil pH must be between 0 and 14.")
    if errs:
        raise SoilInputError(" ".join(errs))
    return SoilValues(vals["N"], vals["P"], vals["K"], vals["pH"])


def resolve_ph(manual_ph: float | None, auto_ph: float | None, use_auto: bool) -> tuple[float, str]:
    """Pick the pH to use and say where it came from. A manual value always wins (override)."""
    if manual_ph is not None:
        return float(manual_ph), "manual (farmer-entered / overridden)"
    if use_auto and auto_ph is not None:
        return float(auto_ph), "ISRIC SoilGrids (modelled estimate)"
    raise SoilInputError("Soil pH is not available: SoilGrids pH was not retrieved and no manual pH was entered.")
