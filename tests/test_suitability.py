import pytest

from src.climate_service import Climatology
from src.config import SEASON_MONTHS
from src.reference_check import load_ranges
from src.suitability import all_suitability, crop_suitability, duration_months, month_span, trapezoid

# SYNTHETIC climates, invented only to exercise the logic (not claims about any real place)
MONSOON = Climatology((22, 24, 27, 28.5, 27.5, 25, 24, 24, 24.5, 24, 22.5, 21.5), (60,) * 12, (3, 5, 10, 45, 110, 80, 110, 140, 190, 160, 60, 15))
COLD = Climatology((-5, -3, 2, 6, 10, 13, 15, 14, 10, 5, 0, -4), (60,) * 12, (40,) * 12)
HOT_WET = Climatology((31,) * 12, (85,) * 12, (320,) * 12)


@pytest.mark.parametrize("x,expected", [(0, 0), (5, 0), (7.5, 0.5), (10, 1), (15, 1), (20, 1), (25, 0.5), (30, 0), (35, 0)])
def test_trapezoid(x, expected):
    assert trapezoid(x, 5, 10, 20, 30) == pytest.approx(expected)


def test_duration_follows_the_recocrop_rule():
    assert duration_months({"min": 80, "max": 200}) == 4          # (80 + 30) days
    assert duration_months({"min": 365, "max": 365}) == 12        # equal min/max: no extra month
    assert duration_months({"min": 330, "max": 365}) == 12        # capped at 12 months
    assert duration_months({"min": 5, "max": 5}) == 1


def test_every_crop_gets_a_score_between_0_and_1():
    res = all_suitability(MONSOON, 6.5, "medium", "kharif")
    assert set(res) == set(load_ranges()["crops"]) and all(0 <= r["suitability"] <= 1 for r in res.values())


def test_freezing_climate_is_unsuitable_for_tropical_crops():
    res = all_suitability(COLD, None, "high", "kharif")
    for crop in ("rice", "banana", "mango", "coconut", "cotton"):
        assert res[crop]["suitability"] == 0 and res[crop]["limiting"] == "temperature"


def test_irrigation_makes_up_a_rain_deficit_but_not_an_excess():
    dry = Climatology((26,) * 12, (50,) * 12, (5,) * 12)
    low = crop_suitability("rice", dry, None, "low", "kharif")["suitability"]
    high = crop_suitability("rice", dry, None, "high", "kharif")["suitability"]
    assert high > low and high == pytest.approx(1.0, abs=0.0) or high > 0.9
    wet = crop_suitability("chickpea", HOT_WET, None, "high", "kharif")["suitability"]
    wet_low = crop_suitability("chickpea", HOT_WET, None, "low", "kharif")["suitability"]
    assert wet == wet_low                                          # too much rain cannot be fixed by irrigation


def test_soil_ph_can_only_lower_the_score():
    base = crop_suitability("rice", HOT_WET, None, "high", "kharif")
    bad = crop_suitability("rice", HOT_WET, 3.0, "high", "kharif")
    assert bad["suitability"] <= base["suitability"] and bad["suitability"] == 0 and bad["limiting"] == "ph"


def test_annual_crops_are_sown_inside_the_chosen_season_only():
    for season, months in SEASON_MONTHS.items():
        r = crop_suitability("maize", MONSOON, 6.5, "high", season)
        assert set(r["best_start_months"]) <= set(months)
    p = crop_suitability("mango", MONSOON, 6.5, "high", "kharif", perennial=True)
    assert len(p["per_start"]) == 12                                # perennials may start in any month


def test_unknown_crop_returns_none():
    assert crop_suitability("quinoa", MONSOON) is None


@pytest.mark.parametrize("months,spans", [([6, 7, 8], [(6, 8)]), ([6, 8], [(6, 6), (8, 8)]), ([11, 12, 1], [(11, 1)]), ([], []), ([3], [(3, 3)]), ([1, 12], [(12, 1)])])
def test_month_span(months, spans):
    assert month_span(months) == spans
