import json

import pandas as pd
import pytest

from src import config as C
from src.data_preprocessing import clean_dataset, load_dataset
from src.reference_check import STATUSES, check_crop, dataset_agreement, load_ranges, status_for

R = {"abs_min": 5.0, "opt_min": 10.0, "opt_max": 20.0, "abs_max": 30.0}


@pytest.mark.parametrize("value,expected", [(None, "na"), (4.9, "below_possible"), (30.1, "above_possible"), (5.0, "below_optimal"), (9.9, "below_optimal"),
                                            (10.0, "optimal"), (15, "optimal"), (20.0, "optimal"), (20.1, "above_optimal"), (30.0, "above_optimal")])
def test_status_boundaries(value, expected):
    assert status_for(value, R) == expected and expected in STATUSES


def test_every_dataset_crop_has_a_reference_entry():
    classes = json.load(open(C.METADATA_PATH))["classes"]
    assert set(classes) <= set(load_ranges()["crops"])


def test_reference_ranges_are_internally_consistent():
    for crop, e in load_ranges()["crops"].items():
        for key in ("temperature_c", "annual_rainfall_mm", "ph"):
            r = e[key]
            assert r["abs_min"] <= r["opt_min"] <= r["opt_max"] <= r["abs_max"], (crop, key, r)
        assert 0 <= e["ph"]["abs_min"] and e["ph"]["abs_max"] <= 14
        assert e["mapping_note"] and e["scientific_name"]


def test_reference_file_states_its_limits_and_source():
    meta = load_ranges()["_meta"]
    assert "expert opinion" in " ".join(meta["caveats"]).lower() and "FAO" in meta["source"] and meta["licence_note"]


def test_check_crop_flags_conditions_outside_the_possible_range():
    ok = check_crop("rice", temperature_c=26, annual_rainfall_mm=1800, ph=6.0)
    assert ok["outside"] == [] and ok["ecocrop_name"]
    hot = check_crop("apple", temperature_c=45, annual_rainfall_mm=900, ph=6.5)
    assert hot["outside"] == ["temperature_c"]
    partial = check_crop("rice", temperature_c=26)                    # missing values are reported as 'na', never guessed
    assert {i["factor"]: i["status"] for i in partial["items"]}["ph"] == "na" and partial["outside"] == []
    assert check_crop("not-a-crop", 20) is None


def test_dataset_agreement_matches_the_saved_report():
    df = clean_dataset(load_dataset())
    agree = dataset_agreement(df)
    saved = json.load(open(C.METRICS_DIR / "dataset_vs_fao_ecocrop.json"))
    assert len(agree) == saved["n_crops"] == 22
    assert abs(agree["temperature_c_in_possible"].mean() - saved["mean_share_in_possible_range"]["temperature_c"]) < 1e-9
    assert abs(agree["annual_rainfall_mm_in_possible"].mean() - saved["mean_share_in_possible_range"]["annual_rainfall_mm"]) < 1e-9


def test_monthly_x12_reading_of_dataset_rainfall_is_supported_by_fao_ranges():
    """Evidence for the documented rainfall convention: read as annual mm the dataset never fits FAO; as monthly x12 it mostly does."""
    saved = json.load(open(C.METRICS_DIR / "dataset_vs_fao_ecocrop.json"))
    assert saved["rainfall_read_as_annual_share_in_possible"] < 0.05
    assert saved["mean_share_in_possible_range"]["annual_rainfall_mm"] > 0.8
