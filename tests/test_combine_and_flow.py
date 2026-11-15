import pytest

from src.climate_service import Climatology, season_values
from src.combine import combine_scores, verdict_for
from src.prediction import RecommenderSet
from src.simple_flow import build_simple_result, default_season, get_weather_for_season
from src.weather_service import WeatherError
from tests.fakes import FakeResponse, FakeSession

MONSOON = Climatology((22, 24, 27, 28.5, 27.5, 25, 24, 24, 24.5, 24, 22.5, 21.5), (60, 52, 48, 55, 66, 76, 80, 81, 80, 78, 72, 66),
                      (3, 5, 10, 45, 110, 80, 110, 140, 190, 160, 60, 15))


def ranked(*crops_probs):
    return [{"rank": i + 1, "crop": c, "probability": p, "probability_text": f"{p:.3f}"} for i, (c, p) in enumerate(crops_probs)]


def fao(**suits):
    return {c: {"suitability": s, "best_start_months": [6], "limiting": None, "perennial": False} for c, s in suits.items()}


def test_combined_is_the_weighted_mean_of_ml_and_fao():
    out = combine_scores(ranked(("rice", 1.0), ("maize", 0.0)), fao(rice=0.6, maize=1.0), {"combined": {"ml": 0.5, "fao": 0.5}})
    d = {x["crop"]: x for x in out}
    assert d["rice"]["combined"] == pytest.approx(0.8) and d["maize"]["combined"] == pytest.approx(0.5)
    assert out[0]["crop"] == "rice"


def test_fao_veto_demotes_a_crop_the_model_loves():
    out = combine_scores(ranked(("rice", 1.0), ("maize", 0.0), ("jute", 0.0)), fao(rice=0.0, maize=1.0, jute=0.4))
    assert out[0]["crop"] == "maize" and next(x for x in out if x["crop"] == "rice")["vetoed"]


def test_without_fao_the_ml_probability_is_used_unchanged():
    out = combine_scores(ranked(("rice", 0.9), ("maize", 0.1)), {})
    assert [(x["crop"], x["combined"]) for x in out] == [("rice", 0.9), ("maize", 0.1)] and out[0]["fao_suitability"] is None


@pytest.mark.parametrize("ml_rank,suit,tag", [(1, 0.9, "both"), (1, 0.2, "ml"), (12, 0.9, "fao"), (12, 0.2, "none"), (3, None, "ml")])
def test_agreement_tags(ml_rank, suit, tag):
    r = [{"rank": i + 1, "crop": f"c{i}", "probability": 0.0, "probability_text": ""} for i in range(14)]
    f = {} if suit is None else {f"c{ml_rank - 1}": {"suitability": suit, "best_start_months": [], "limiting": None, "perennial": False}}
    x = next(e for e in combine_scores(r, f) if e["crop"] == f"c{ml_rank - 1}")
    assert x["agreement"] == tag


@pytest.mark.parametrize("ml_rank,suit,verdict", [(1, 0.9, "good"), (8, 0.9, "possible"), (20, 0.5, "possible"), (20, 0.1, "poor"),
                                                  (1, 0.05, "poor"), (2, None, "good"), (6, None, "possible"), (15, None, "poor")])
def test_verdicts_including_fao_veto(ml_rank, suit, verdict):
    assert verdict_for({"ml_rank": ml_rank, "fao_suitability": suit}) == verdict


def test_default_season_covers_every_month():
    from datetime import date
    assert {default_season(date(2026, m, 15)) for m in range(1, 13)} == {"kharif", "rabi", "zaid"}
    assert default_season(date(2026, 7, 1)) == "kharif" and default_season(date(2026, 12, 1)) == "rabi" and default_season(date(2026, 4, 1)) == "zaid"


class Router:
    """Fake HTTP: NASA responds / fails, Open-Meteo responds / fails - chosen per test."""
    def __init__(self, nasa_ok=True, om_ok=True):
        self.nasa_ok, self.om_ok = nasa_ok, om_ok

    def get(self, url, params=None, timeout=None, headers=None):
        if "nasa" in url:
            keys = __import__("src.climate_service", fromlist=["x"]).MONTH_KEYS
            par = {"T2M": {k: 25.0 for k in keys}, "RH2M": {k: 70.0 for k in keys}, "PRECTOTCORR": {k: 3.0 for k in keys}}
            return FakeResponse(200, {"properties": {"parameter": par}}) if self.nasa_ok else FakeResponse(503, {})
        if "archive-api" in url:                                   # must be checked BEFORE the forecast host (its name contains 'api.open-meteo.com')
            import calendar
            times, vals = [], []
            for y in range(2021, 2026):
                for m in range(1, 13):
                    for d in range(1, calendar.monthrange(y, m)[1] + 1):
                        times.append(f"{y}-{m:02d}-{d:02d}"); vals.append(4.0)
            return FakeResponse(200, {"daily": {"time": times, "precipitation_sum": vals}}) if self.om_ok else FakeResponse(500, {})
        if "api.open-meteo.com" in url:
            return FakeResponse(200, {"current": {"time": "t", "temperature_2m": 27.0, "relative_humidity_2m": 65}}) if self.om_ok else FakeResponse(500, {})
        raise AssertionError("unexpected url " + url)


def test_weather_uses_nasa_climatology_first():
    w = get_weather_for_season(13.3, 77.1, "kharif", session=Router())
    assert w["clim"] is not None and not w["approximate"] and "NASA" in w["source"]
    assert w["values"] == {"temperature": 25.0, "humidity": 70.0, "rainfall": round(3.0 * (30 + 31 + 31 + 30 + 31) / 5, 1)}


def test_weather_falls_back_to_openmeteo_without_monthly_climate():
    w = get_weather_for_season(13.3, 77.1, "kharif", session=Router(nasa_ok=False))
    assert w["clim"] is None and w["approximate"] and w["values"]["temperature"] == 27.0 and "Open-Meteo" in w["source"]


def test_weather_raises_when_every_source_fails():
    with pytest.raises(WeatherError):
        get_weather_for_season(13.3, 77.1, "kharif", session=Router(nasa_ok=False, om_ok=False))


@pytest.fixture(scope="module")
def rset():
    return RecommenderSet.load()


def weather():
    sv = season_values(MONSOON, "kharif")
    return {"values": {k: sv[k] for k in ("temperature", "humidity", "rainfall")}, "clim": MONSOON, "source": "test", "approximate": False, "annual_rain_mm": sv["annual_rain_mm"]}


def test_simple_result_has_three_complete_crops_and_works_without_soil(rset):
    r = build_simple_result(weather(), {}, "kharif", "medium", 1.0, None, rset)
    assert r["variant"] == "climate" and len(r["items"]) == 3 and r["has_fao"] and r["asked"] is None
    for i in r["items"]:
        assert 1 <= i["stars"] <= 5 and i["agreement"] in ("both", "ml", "fao", "none") and i["water_need"] in ("low", "medium", "high")
        assert i["perennial"] or i["best_start_months"]
    assert [i["final_rank"] for i in r["items"]] == [1, 2, 3] and len({i["crop"] for i in r["items"]}) == 3


def test_more_soil_data_selects_a_richer_model(rset):
    assert build_simple_result(weather(), {"ph": 6.4}, "kharif", "low", 1.0, None, rset)["variant"] == "climate_ph"
    assert build_simple_result(weather(), {"N": 80, "P": 40, "K": 40, "ph": 6.4}, "kharif", "low", 1.0, None, rset)["variant"] == "full"
    r = build_simple_result(weather(), {"N": 80}, "kharif", "low", 1.0, None, rset)
    assert r["variant"] == "climate" and r["ignored"] == ["N"]


def test_a_crop_the_farmer_names_gets_a_verdict(rset):
    rainfed = build_simple_result(weather(), {}, "kharif", "low", 1.0, "rice", rset)["asked"]
    irrigated = build_simple_result(weather(), {}, "kharif", "high", 1.0, "rice", rset)["asked"]
    assert rainfed["verdict"] == "poor" and rainfed["limiting"] == "rainfall"             # dry climate + rain only: FAO says (almost) impossible
    assert irrigated["fao_suitability"] > rainfed["fao_suitability"] and irrigated["verdict"] in ("good", "possible")


def test_without_monthly_climate_there_is_no_fao_score_but_still_a_result(rset):
    w = weather(); w["clim"] = None; w["approximate"] = True
    r = build_simple_result(w, {}, "kharif", "low", 1.0, "rice", rset)
    assert not r["has_fao"] and len(r["items"]) == 3 and all(i["fao_suitability"] is None for i in r["items"]) and r["asked"]["verdict"] in ("good", "possible", "poor")


def test_invalid_values_are_rejected(rset):
    w = weather(); w["values"] = {**w["values"], "humidity": 150}
    with pytest.raises(Exception):
        build_simple_result(w, {}, "kharif", "low", 1.0, None, rset)
