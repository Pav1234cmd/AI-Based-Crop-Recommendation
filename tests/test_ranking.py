import copy

import pytest

from src.ranking import (FarmerProfile, RankingConfigError, area_to_hectares, load_crop_traits, load_weights, rank_candidates)

CANDS = [{"rank": 1, "crop": "rice", "probability": 0.60}, {"rank": 2, "crop": "jute", "probability": 0.30},
         {"rank": 3, "crop": "chickpea", "probability": 0.10}]


@pytest.fixture(scope="module")
def cfg():
    return load_weights()


@pytest.fixture(scope="module")
def traits():
    return load_crop_traits()


def farmer(**kw):
    base = dict(land_area_ha=2.0, water_availability="high", season="kharif", preferred_crops=[], preferred_categories=[])
    base.update(kw)
    return FarmerProfile(**base)


def test_weights_come_from_yaml_and_are_valid(cfg):
    assert set(cfg["weights"]) == {"ml_suitability", "water", "season", "preference", "land", "slope"}


def test_ml_probability_is_never_modified(cfg, traits):
    out = rank_candidates(CANDS, farmer(), traits, cfg)
    assert {r["crop"]: r["ml_probability"] for r in out} == {"rice": 0.6, "jute": 0.3, "chickpea": 0.1}


def test_scores_between_zero_and_one(cfg, traits):
    for r in rank_candidates(CANDS, farmer(preferred_crops=["rice"]), traits, cfg):
        assert 0 <= r["farmer_fit_score"] <= 1
        assert all(0 <= c["score"] <= 1 for c in r["components"].values())
        assert abs(sum(c["weight"] for c in r["components"].values()) - 1) < 1e-9


def test_water_shortage_reorders_candidates(cfg, traits):
    """Low water + rabi season should lift low-water chickpea above high-water rice/jute."""
    out = rank_candidates(CANDS, farmer(water_availability="low", season="rabi", preferred_crops=["chickpea"]), traits, cfg)
    assert out[0]["crop"] == "chickpea" and out[0]["changed_vs_ml"]


def test_ml_dominates_when_everything_is_suitable(cfg, traits):
    out = rank_candidates(CANDS, farmer(water_availability="high", season="kharif"), traits, cfg)
    assert [r["crop"] for r in out][:2] == ["rice", "jute"]


def test_preference_neutral_when_none_given(cfg, traits):
    out = rank_candidates(CANDS, farmer(), traits, cfg)
    assert {r["components"]["preference"]["score"] for r in out} == {0.5}


def test_changing_yaml_weights_changes_result(cfg, traits):
    c2 = copy.deepcopy(cfg)
    c2["weights"].update({"ml_suitability": 0.0, "water": 1.0, "season": 0.0, "preference": 0.0, "land": 0.0, "slope": 0.0})
    out = rank_candidates(CANDS, farmer(water_availability="low"), traits, c2)
    assert out[0]["crop"] == "chickpea"           # purely water-driven when ML weight is 0


def test_perennial_on_marginal_land_scores_lower(cfg, traits):
    c = [{"rank": 1, "crop": "banana", "probability": 1.0}]
    small = rank_candidates(c, farmer(land_area_ha=0.5), traits, cfg)[0]["components"]["land"]["score"]
    big = rank_candidates(c, farmer(land_area_ha=3), traits, cfg)[0]["components"]["land"]["score"]
    assert small < big


@pytest.mark.parametrize("bad", [dict(land_area_ha=0), dict(land_area_ha=-1), dict(water_availability="huge"), dict(season="winter")])
def test_invalid_farmer_input_rejected(cfg, traits, bad):
    with pytest.raises(ValueError):
        rank_candidates(CANDS, farmer(**bad), traits, cfg)


def test_bad_config_rejected(tmp_path):
    p = tmp_path / "w.yaml"; p.write_text("weights: {ml_suitability: -1}")
    with pytest.raises(RankingConfigError):
        load_weights(p)
    with pytest.raises(RankingConfigError):
        load_weights(tmp_path / "missing.yaml")


def test_area_conversion():
    assert abs(area_to_hectares(2.47105, "acre") - 1.0) < 1e-6 and area_to_hectares(3, "hectare") == 3


def test_all_dataset_crops_have_traits(traits):
    import joblib
    from src import config as C
    classes = joblib.load(C.MODEL_PATH)["classes"]
    assert set(classes) <= set(traits)
