"""Terrace-farming logic that does not need Streamlit (so it can be tested): crop groups for a land type, the time-of-year guess,
the crop x land suitability matrix, the weight table, and the read-aloud script of the farmers' screen.
Scores come from config/ranking_weights.yaml (configurable domain assumptions) and classes from crop_traits.json -> slope_class."""
from __future__ import annotations

import re
import unicodedata
from datetime import date

import pandas as pd

from .ranking import LAND_SLOPES, COMPONENTS, load_crop_traits, load_weights, slope_assessment

PHASES = ("before_rains", "heavy_rain", "after_rains", "dry_season")


def default_phase(today: date | None = None) -> str:
    """Rough guess from the calendar month (the farmer can change it): Mar-May before the rains, Jun-Sep rains, Oct-Nov after, Dec-Feb dry."""
    m = (today or date.today()).month
    return "before_rains" if m in (3, 4, 5) else "heavy_rain" if m in (6, 7, 8, 9) else "after_rains" if m in (10, 11) else "dry_season"


def crop_groups(land_slope: str, traits: dict | None = None, cfg: dict | None = None) -> dict[str, list[str]]:
    """{'good': [...], 'care': [...], 'avoid': [...]} - each list ordered by slope score (best first), then by name."""
    cfg = cfg or load_weights()
    traits = traits if traits is not None else load_crop_traits()
    out: dict[str, list[tuple[float, str]]] = {"good": [], "care": [], "avoid": []}
    for crop in traits:
        a = slope_assessment(crop, land_slope, traits, cfg)
        key = {"flat": "good", "fine": "good", "care": "care", "poor": "avoid", "unknown": "care"}[a["bucket"]]
        out[key].append((-a["score"], crop))
    return {k: [c for _, c in sorted(v)] for k, v in out.items()}


def suitability_matrix(traits: dict | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Rows = crops, columns = land types (+ the crop's slope class). Values are the configured slope scores."""
    cfg = cfg or load_weights()
    traits = traits if traits is not None else load_crop_traits()
    rows = []
    for crop in sorted(traits):
        row = {"crop": crop, "slope_class": traits[crop].get("slope_class")}
        for land in LAND_SLOPES:
            row[land] = slope_assessment(crop, land, traits, cfg)["score"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("crop")


def weight_table(cfg: dict | None = None) -> dict[str, float]:
    """Normalised weights of the farmer-fit components, in percent."""
    cfg = cfg or load_weights()
    w = {c: float(cfg["weights"][c]) for c in COMPONENTS}
    total = sum(w.values())
    return {c: 100.0 * v / total for c, v in w.items()}


def _plain(s: str) -> str:
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("So", "Sk", "Cs") and ch not in "\ufe0f\u200d")
    return re.sub(r"\s+", " ", s).strip()


def _sentence(s: str) -> str:
    s = _plain(s).rstrip(" ;,:")
    return s if (not s or s[-1] in ".!?\u0964") else s + "."


def build_terrace_speech(T, kb: dict, land_slope: str, phase: str, groups: dict, crop_name) -> str:
    """What the farmer hears: the land type, what to do now, and which crops suit the land (kb is the already-translated terrace guide)."""
    parts = [_sentence(T("tr.say.intro", land=T(f"landname.{land_slope}"))), _sentence(kb["land_levels"][land_slope]),
             _sentence(T("tr.say.now", phase=_plain(T(f"tr.phase.{phase}"))))]
    parts += [_sentence(x) for x in kb["seasonal"][phase]]
    if land_slope != "flat":
        if groups.get("good"):
            parts.append(_sentence(T("tr.say.crops", crops=", ".join(crop_name(c) for c in groups["good"]))))
        elif groups.get("care"):                                    # e.g. steep land without terraces: nothing is plainly 'good'
            parts.append(_sentence(T("tr.say.care", crops=", ".join(crop_name(c) for c in groups["care"]))))
    parts.append(_sentence(kb["disclaimer"]))
    return " ".join(p for p in parts if p)
