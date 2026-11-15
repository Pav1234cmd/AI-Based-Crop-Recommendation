import json

import pytest

from src import config as C
from src import organic_guidance as og


def test_every_dataset_crop_has_guidance():
    classes = json.load(open(C.METADATA_PATH))["classes"]
    assert all(og.get_crop_guidance(c) for c in classes)


def test_required_fertilizer_methods_and_fields():
    m = og.get_fertilizer_methods()
    assert set(m) == {"compost", "vermicompost", "green_manure", "bio_fertilizers", "organic_amendments"}
    for v in m.values():
        for f in ("materials", "preparation", "general_use", "precautions", "advantages", "limitations"):
            assert v[f]


def test_knowledge_base_contains_no_application_rates():
    import re
    text = " ".join(open(C.KB_DIR / n, encoding="utf-8").read() for n in ("organic_farming.json", "organic_fertilizers.json", "organic_methods.json"))
    assert not re.search(r"\b\d+(\.\d+)?\s*(kg|g|t|tonnes?|quintals?|litres?|l|ml)\s*(/|per)\s*(ha|acre|hectare|plant|tree)", text, re.I)


def test_comparison_covers_required_aspects():
    aspects = " ".join(r["aspect"].lower() for r in og.get_comparison()["rows"])
    for k in ("nutrient", "soil", "pest", "chemical", "sustainab", "labour", "limitation"):
        assert k in aspects


def test_ph_bands():
    assert og.ph_guidance(4.8)["label"] == "acidic" and og.ph_guidance(6.8)["label"] == "near-neutral" and og.ph_guidance(8.2)["label"] == "alkaline"


def test_nutrient_context_relative_to_training_profile():
    prof = {"rice": {n: {"p25": 40, "p50": 50, "p75": 60} for n in ("N", "P", "K")}}
    items = {i["nutrient"]: i for i in og.nutrient_context("rice", {"N": 10, "P": 50, "K": 99}, prof)["items"]}
    assert items["N"]["status"] == "below typical" and items["N"]["related_practices"]
    assert items["P"]["status"] == "within typical" and items["K"]["status"] == "above typical"
    assert "unavailable" in og.nutrient_context("rice", {"N": 1, "P": 1, "K": 1}, {})


def test_missing_kb_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(og, "KB_DIR", tmp_path)
    with pytest.raises(og.KnowledgeBaseError):
        og._load("organic_farming.json")


def test_every_crop_has_fertilizer_table_and_weather_advice():
    classes = json.load(open(C.METADATA_PATH))["classes"]
    for c in classes:
        g = og.get_crop_guidance(c)
        assert g["fertilizer_guidance"]["organic"] and g["fertilizer_guidance"]["conventional"] and g["fertilizer_guidance"]["note"]
        for k in ("heavy_rainfall", "low_rainfall", "high_temperature", "high_humidity"):
            assert g["weather_condition_advice"][k]


def test_condition_context_triggers_advice_only_outside_typical_range():
    prof = {"rice": {f: {"p25": 40, "p50": 50, "p75": 60} for f in ("rainfall", "temperature", "humidity")}}
    items = {i["factor"]: i for i in og.condition_context("rice", {"rainfall": 200, "temperature": 50, "humidity": 30}, prof)["items"]}
    assert items["Rainfall"]["status"] == "higher than typical" and "drain" in items["Rainfall"]["advice"].lower()
    assert items["Humidity"]["status"] == "lower than typical" and items["Humidity"]["advice"] is None
    quiet = og.condition_context("rice", {"rainfall": 50, "temperature": 50, "humidity": 50}, prof)["items"]
    assert all(i["advice"] is None for i in quiet)


def test_glossary_has_no_numbers_for_doses():
    gl = og.get_conventional_glossary()
    import re
    assert gl["items"] and not re.search(r"\d", json.dumps(gl["items"]))
