"""Terrace-garden (roof / balcony) plant-fit model - plain Python, no Streamlit, fully testable.

Given what the gardener has (sunlight, largest container, how often they can water, roof strength, season, experience, goals) every plant gets a
transparent score from six components (sun, container, water, season, goal, difficulty), weights and tables in config/garden_weights.yaml.
Everything here is a configurable domain assumption from general gardening knowledge - not measured, not reviewed by an expert - and the app says
so. The roof-strength answer only LIMITS the container size; it is never a structural judgement (always ask a qualified engineer)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from . import config as C

SUN_LEVELS = ("full", "partial", "shade")
SIZES = ("small", "medium", "large", "very_large")
EFFORTS = ("daily", "some", "rare")
EXPERIENCES = ("beginner", "some", "experienced")
ROOFS = ("strong", "unsure", "weak")
GOALS = ("leafy", "fruit_veg", "climber", "root", "herb", "flower", "fruit")
LEVELS = ("low", "medium", "high")
COMPONENTS = ("sun", "container", "water", "season", "goal", "difficulty")
GARDEN_CONFIG_PATH = C.PROJECT_ROOT / "config" / "garden_weights.yaml"


class GardenConfigError(Exception):
    pass


@dataclass
class GardenProfile:
    sun: str = "full"
    container: str = "medium"          # largest container you can use
    water: str = "some"                # how often you can water: daily / some / rare
    roof: str = "unsure"
    season: str = "kharif"
    experience: str = "beginner"
    goals: list = field(default_factory=list)

    def validate(self):
        for name, value, allowed in (("sun", self.sun, SUN_LEVELS), ("container", self.container, SIZES), ("water", self.water, EFFORTS), ("roof", self.roof, ROOFS),
                                     ("season", self.season, C.SEASONS), ("experience", self.experience, EXPERIENCES)):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {list(allowed)} (got {value!r}).")
        bad = [g for g in self.goals if g not in GOALS]
        if bad:
            raise ValueError(f"unknown goals {bad}; choose from {list(GOALS)}.")


@lru_cache(maxsize=1)
def load_garden_config(path: str | None = None) -> dict:
    p = Path(path) if path else GARDEN_CONFIG_PATH
    if not p.exists():
        raise GardenConfigError(f"Garden configuration not found at '{p}'.")
    try:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        w = cfg["weights"]
        if set(w) != set(COMPONENTS) or any(not isinstance(v, (int, float)) or v < 0 for v in w.values()) or sum(w.values()) <= 0:
            raise GardenConfigError("weights must define sun, container, water, season, goal, difficulty (non-negative, not all 0).")
        t = cfg["thresholds"]
        if not (0 <= t["veto_below"] < t["possible"] < t["good"] <= 1):
            raise GardenConfigError("thresholds must satisfy 0 <= veto_below < possible < good <= 1.")
        for key in ("sun", "container_steps", "water_shortfall", "season", "goal", "difficulty", "watering_supply", "roof_caps"):
            cfg[key]
    except (KeyError, yaml.YAMLError) as exc:
        raise GardenConfigError(f"Invalid garden configuration: {exc}") from exc
    return cfg


@lru_cache(maxsize=1)
def load_plants() -> list[dict]:
    path = C.KB_DIR / "terrace_garden_plants.json"
    if not path.exists():
        raise GardenConfigError(f"Plant file not found at '{path}'.")
    return json.loads(path.read_text(encoding="utf-8"))["plants"]


def effective_container(profile: GardenProfile, cfg: dict) -> str:
    """The largest container size that is allowed: the gardener's own limit, capped by what the roof answer allows."""
    cap = cfg["roof_caps"][profile.roof]
    return SIZES[min(SIZES.index(profile.container), SIZES.index(cap))]


def assess(plant: dict, profile: GardenProfile, cfg: dict | None = None) -> dict:
    cfg = cfg or load_garden_config()
    profile.validate()
    avail = effective_container(profile, cfg)
    steps = max(0, SIZES.index(plant["container"]) - SIZES.index(avail))
    supply = cfg["watering_supply"][profile.water]
    short = max(0, LEVELS.index(plant["water"]) - LEVELS.index(supply))
    in_season = "all_year" in plant["seasons"] or profile.season in plant["seasons"]
    comp = {
        "sun": float(cfg["sun"][plant["sun"]][profile.sun]),
        "container": float(cfg["container_steps"][min(steps, 2)]),
        "water": float(cfg["water_shortfall"][min(short, 2)]),
        "season": float(cfg["season"]["in_season" if in_season else "out_of_season"]),
        "goal": float(cfg["goal"]["no_preference" if not profile.goals else "match" if plant["category"] in profile.goals else "other"]),
        "difficulty": float(cfg["difficulty"][profile.experience][plant["difficulty"]]),
    }
    w = cfg["weights"]
    score = sum(w[c] * comp[c] for c in COMPONENTS) / sum(w.values())
    t = cfg["thresholds"]
    vetoed = any(comp[c] <= t["veto_below"] for c in ("sun", "container", "water"))
    group = "not_now" if vetoed or score < t["possible"] else "good" if score >= t["good"] else "possible"
    weak = [c for c in ("sun", "container", "water", "season", "difficulty") if comp[c] < 0.8]
    reasons = sorted(weak, key=lambda c: comp[c])
    return {"id": plant["id"], "plant": plant, "score": float(score), "group": group, "components": comp, "reasons": reasons,
            "vetoed": vetoed, "available_container": avail}


def recommend(profile: GardenProfile, plants: list[dict] | None = None, cfg: dict | None = None) -> list[dict]:
    """All plants, best first (score, then name for a stable order)."""
    cfg = cfg or load_garden_config()
    plants = plants if plants is not None else load_plants()
    out = [assess(p, profile, cfg) for p in plants]
    out.sort(key=lambda r: (-round(r["score"], 9), r["id"]))
    return out


def groups(results: list[dict]) -> dict[str, list[dict]]:
    return {k: [r for r in results if r["group"] == k] for k in ("good", "possible", "not_now")}


def weight_percent(cfg: dict | None = None) -> dict[str, float]:
    cfg = cfg or load_garden_config()
    w = cfg["weights"]
    total = sum(w.values())
    return {c: 100.0 * w[c] / total for c in COMPONENTS}


def build_garden_speech(T, kb: dict, grouped: dict, profile: GardenProfile, plant_name, max_best: int = 8, max_possible: int = 6) -> str:
    """What the gardener hears: a safety reminder when the roof is not confirmed strong, the best plants, the possible ones, a care tip for the season and the caution."""
    from .terrace import _plain, _sentence
    parts = [_sentence(T("g.say.intro"))]
    if profile.roof != "strong":
        parts.append(_sentence(kb["safety"][0]))
    best = [plant_name(r["id"]) for r in grouped["good"][:max_best]]
    poss = [plant_name(r["id"]) for r in grouped["possible"][:max_possible]]
    if best:
        parts.append(_sentence(T("g.say.best", plants=", ".join(best))))
    if poss:
        parts.append(_sentence(T("g.say.possible", plants=", ".join(poss))))
    care = {"kharif": "monsoon", "rabi": "winter", "zaid": "summer"}[profile.season]
    parts += [_sentence(x) for x in kb["seasonal"][care][:2]]
    parts.append(_sentence(kb["disclaimer"]))
    return " ".join(p for p in parts if p)
