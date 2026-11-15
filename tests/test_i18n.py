import json
import re
from pathlib import Path

import pytest

from src import config as C
from src.i18n import LANGS, kb_coverage, kb_strings, placeholders, t, translate_kb, ui_strings

KN, HI = re.compile(r"[\u0C80-\u0CFF]"), re.compile(r"[\u0900-\u097F]")
SCRIPT = {"kn": KN, "hi": HI}
APP = Path(__file__).resolve().parent.parent / "app.py"


def test_three_languages_registered():
    assert set(LANGS) == {"en", "kn", "hi"}


@pytest.mark.parametrize("lang", ["kn", "hi"])
def test_ui_keys_and_placeholders_match_english(lang):
    en, tr = ui_strings("en"), ui_strings(lang)
    assert set(en) == set(tr), (set(en) ^ set(tr))
    for k in en:
        assert placeholders(en[k]) == placeholders(tr[k]), k


@pytest.mark.parametrize("lang", ["kn", "hi"])
def test_ui_translations_use_native_script(lang):
    tr = ui_strings(lang)
    no_script = [k for k, v in tr.items() if not SCRIPT[lang].search(v)]
    # only keys that are intentionally language-neutral may lack native script (e.g. the trilingual language label)
    assert set(no_script) <= {"lang.label", "ph.range", "loc.lat_ph", "loc.lon_ph", "s.season_opt"} | {k for k in tr if k.startswith("loc.lat") or k.startswith("loc.lon")}, no_script


def test_every_static_key_used_in_app_exists():
    root = APP.parent
    src = "\n".join((root / f).read_text(encoding="utf-8") for f in ("app.py", "src/ui_simple.py", "src/voice.py", "src/ui_terrace.py", "src/ui_garden.py"))
    keys = set(re.findall(r'\bT\("([^"]+)"', src)) | set(re.findall(r"\bT\('([^']+)'", src))
    en = ui_strings("en")
    dynamic_prefixes = ("feature.short.", "lab.", "prac.", "ref.f.", "factor.", "ref.status.", "status.", "lvl.", "s.trust.", "s.verdict.", "s.limit.", "v.slot.", "s.limit", "unit.", "s.slope_tag.", "landname.", "tr.", "tr.phase.", "trd.class.", "g.cat.", "g.care.", "g.why.", "g.", "gd.", "plant.", "season.", "lvl.")
    missing = [k for k in keys if k not in en and k not in dynamic_prefixes]
    assert not missing, missing


def test_dynamic_key_families_complete():
    en = ui_strings("en")
    classes = json.load(open(C.METADATA_PATH))["classes"]
    need = [f"crop.{c}" for c in classes] + [f"season.{s}" for s in C.SEASONS] + [f"water.{w}" for w in ("low", "medium", "high")] \
        + [f"lvl.{w}" for w in ("low", "medium", "high")] + [f"feature.{f}" for f in C.FEATURES] + [f"feature.short.{f}" for f in C.FEATURES] \
        + [f"cat.{c}" for c in ("cereal", "pulse", "fruit", "fibre", "plantation")] + [f"comp.{c}" for c in ("ml_suitability", "water", "season", "preference", "land")] \
        + [f"status.{s}" for s in ("below typical", "above typical", "within typical", "higher than typical", "lower than typical")] \
        + [f"factor.{f}" for f in ("Rainfall", "Temperature", "Humidity")] + [f"dir.{d}" for d in ("supports", "works against", "neutral")] \
        + [f"shap.{s}" for s in ("strong", "moderate", "slight")] + [f"wxk.{k}" for k in ("heavy_rainfall", "low_rainfall", "high_temperature", "high_humidity")] \
        + [f"loc.src.{s}" for s in ("gps", "manual_coordinates", "geocoded")] \
        + [f"land.{x}" for x in ("flat", "gentle", "steep_terraced", "steep")] + [f"landname.{x}" for x in ("flat", "gentle", "steep_terraced", "steep")] \
        + [f"why.slope.{x}" for x in ("flat", "fine", "care", "poor")] + [f"s.slope_tag.{x}" for x in ("fine", "care", "poor")] + ["comp.slope", "farm.slope", "s.slope_q"] \
        + [f"tr.phase.{x}" for x in ("before_rains", "heavy_rain", "after_rains", "dry_season")] + [f"tr.{x}" for x in ("good", "care", "avoid")] \
        + [f"trd.class.{x}" for x in ("slope_tolerant", "terrace_friendly", "slope_sensitive")] + [f"trd.bucket.{x}" for x in ("flat", "fine", "care", "poor")] \
        + [f"trd.tab.{x}" for x in ("concept", "types", "crops", "calendar", "organic", "model", "limits")] + [f"tr.level_{x}" for x in ("simple", "detailed")] \
        + ["s.mode_terrace", "s.mode_garden"] \
        + [f"plant.{p['id']}" for p in json.load(open(C.KB_DIR / "terrace_garden_plants.json", encoding="utf-8"))["plants"]] \
        + [f"g.{a}.{b}" for a, bs in (("sun", ("full", "partial", "shade")), ("size", ("small", "medium", "large", "very_large")), ("eff", ("daily", "some", "rare")),
                                      ("roof", ("strong", "unsure", "weak")), ("exp", ("beginner", "some", "experienced")), ("cat", ("leafy", "fruit_veg", "climber", "root", "herb", "flower", "fruit")),
                                      ("plantsun", ("full", "partial")), ("sizeword", ("small", "medium", "large", "very_large")), ("harvest", ("quick", "medium", "long")),
                                      ("diff", ("easy", "medium", "hard")), ("care", ("summer", "monsoon", "winter")), ("group", ("good", "possible", "not_now")),
                                      ("why", ("ok", "sun", "container", "water", "season", "difficulty", "label"))) for b in bs] \
        + [f"gd.tab.{x}" for x in ("concept", "safety", "containers", "plants", "model", "care", "calendar", "limits")] + [f"gd.comp.{x}" for x in ("sun", "container", "water", "season", "goal", "difficulty")] \
        + [f"gd.care.{x}" for x in ("watering", "feeding", "pests")] + [f"g.level_{x}" for x in ("simple", "detailed")] \
        + [f"ref.status.{s}" for s in ("optimal", "below_optimal", "above_optimal", "below_possible", "above_possible", "na")] \
        + [f"ref.f.{f}" for f in ("temperature_c", "annual_rainfall_mm", "ph")] \
        + [f"prac.{p}" for p in ["soil_preparation", "nutrient_management", "rotation_or_intercropping", "water_management", "weed_management",
                                 "pest_disease_management", "notes", "crop_rotation", "organic_matter_management", "mulching", "pest_management",
                                 "soil_ph_management", "sustainable_water_and_soil"]] + [f"lab.{k}" for k in ("materials", "preparation", "precautions", "advantages", "limitations", "general_use")]
    assert [k for k in need if k not in en] == []


def test_every_ranking_reason_has_a_translation_key():
    from src.ranking import FarmerProfile, rank_candidates
    cands = [{"rank": 1, "crop": "rice", "probability": 0.6}, {"rank": 2, "crop": "chickpea", "probability": 0.3}, {"rank": 3, "crop": "banana", "probability": 0.1}]
    en = ui_strings("en")
    lands = [FarmerProfile(0.5, "low", "rabi", ["chickpea"], ["fruit"], x) for x in ("flat", "gentle", "steep_terraced", "steep")]
    for f in lands + [FarmerProfile(3, "high", "kharif", [], [])]:
        for r in rank_candidates(cands, f):
            for comp in r["components"].values():
                assert f"why.{comp['reason']['key']}" in en, comp["reason"]


def test_status_strings_emitted_by_code_have_keys():
    from src import organic_guidance as og
    en = ui_strings("en")
    prof = {"rice": {f: {"p25": 40, "p50": 50, "p75": 60} for f in ("N", "P", "K", "rainfall", "temperature", "humidity")}}
    for vals in ({"N": 1, "P": 50, "K": 99, "rainfall": 1, "temperature": 99, "humidity": 50}, {"N": 99, "P": 50, "K": 1, "rainfall": 99, "temperature": 1, "humidity": 1}):
        for it in og.nutrient_context("rice", vals, prof)["items"]:
            assert f"status.{it['status']}" in en
        for it in og.condition_context("rice", vals, prof)["items"]:
            assert f"status.{it['status']}" in en and f"factor.{it['factor']}" in en


@pytest.mark.parametrize("lang", ["kn", "hi"])
def test_knowledge_base_fully_translated(lang):
    cov = kb_coverage(lang)
    assert cov["total"] == len(kb_strings()) > 400
    assert cov["missing"] == [], cov["missing"][:3]
    table = json.load(open(C.PROJECT_ROOT / "data" / "i18n" / f"kb_{lang}.json", encoding="utf-8"))
    no_script = [en for en, tr in table.items() if not SCRIPT[lang].search(tr)]
    assert not no_script, no_script[:3]


@pytest.mark.parametrize("lang", ["kn", "hi"])
def test_no_quantity_patterns_slipped_into_translations(lang):
    """Translations must not introduce application rates that the English knowledge base deliberately omits."""
    table = json.load(open(C.PROJECT_ROOT / "data" / "i18n" / f"kb_{lang}.json", encoding="utf-8"))
    text = " ".join(table.values())
    assert not re.search(r"\d+\s*(ಕೆಜಿ|ಕಿ\.ಗ್ರಾಂ|ಗ್ರಾಂ|किलो|किग्रा|ग्राम|ಲೀಟರ್|लीटर|ಟನ್|टन|ಕ್ವಿಂಟಾಲ್|क्विंटल)", text)


def test_translate_kb_behaviour():
    from src import organic_guidance as og
    g = og.get_crop_guidance("rice")
    assert translate_kb(g, "en") is g                                   # English is returned untouched
    kn = translate_kb(g, "kn")
    assert KN.search(kn["soil_preparation"]) and kn.keys() == g.keys()    # same structure, translated text
    assert translate_kb("unknown sentence xyz", "hi") == "unknown sentence xyz"   # unknown text falls back to English
    assert translate_kb({"a": ["x", {"b": 3}]}, "kn") == {"a": ["x", {"b": 3}]}   # non-text values pass through


def test_t_fallbacks():
    assert t("loc.search", "kn") != t("loc.search", "en")
    assert t("loc.search", "xx") == t("loc.search", "en")                 # unknown language -> English
    assert t("no.such.key", "hi") == "no.such.key"                        # unknown key -> the key itself
    assert t("res.rank", "hi", n=2) == t("res.rank", "hi").replace("{n}", "2")
    assert "{n}" in t("res.rank", "en", wrong=1)                          # bad format args never crash


def test_translations_do_not_alter_knowledge_base_source():
    """The English knowledge base must remain the single source of truth (no translated text inside it)."""
    for f in ("organic_farming.json", "organic_fertilizers.json", "organic_methods.json"):
        txt = (C.KB_DIR / f).read_text(encoding="utf-8")
        assert not KN.search(txt) and not HI.search(txt)
