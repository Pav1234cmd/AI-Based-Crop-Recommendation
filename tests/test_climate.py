import pytest

from src import climate_service as CS
from src.config import SEASON_MONTHS
from src.weather_service import WeatherDataMissingError, WeatherServiceError
from tests.fakes import FakeResponse, FakeSession, network_session, timeout_session


def body(t=20.0, rh=70.0, rain_day=2.0, overrides=None):
    par = {"T2M": {k: t for k in CS.MONTH_KEYS + ["ANN"]}, "RH2M": {k: rh for k in CS.MONTH_KEYS + ["ANN"]},
           "PRECTOTCORR": {k: rain_day for k in CS.MONTH_KEYS + ["ANN"]}}
    for (p, k), v in (overrides or {}).items():
        par[p][k] = v
    return {"properties": {"parameter": par}}


def test_parse_converts_mm_per_day_to_mm_per_month():
    c = CS.parse_climatology(body(rain_day=2.0))
    assert c.rain_mm_month[0] == 62.0 and c.rain_mm_month[1] == 56.5          # Jan 31 d, Feb 28.25 d
    assert abs(c.annual_rain_mm - 2.0 * sum(CS.DAYS_IN_MONTH)) < 1.0 and len(c.temp_c) == 12


def test_request_uses_agroclimatology_point_climatology():
    s = FakeSession(FakeResponse(200, body()))
    CS.get_climatology(13.3, 77.1, session=s)
    url, params, _ = s.calls[0]
    assert url == CS.NASA_POWER_URL and "climatology/point" in url
    assert params["community"] == "AG" and set(params["parameters"].split(",")) == {"T2M", "RH2M", "PRECTOTCORR"} and params["format"] == "JSON"


@pytest.mark.parametrize("bad", [{("T2M", "JUN"): -999}, {("RH2M", "JAN"): 150}, {("PRECTOTCORR", "MAR"): -3}, {("T2M", "APR"): None}])
def test_fill_values_and_impossible_values_are_rejected(bad):
    with pytest.raises(WeatherDataMissingError):
        CS.parse_climatology(body(overrides=bad))


@pytest.mark.parametrize("b", [{}, {"properties": {}}, {"properties": {"parameter": {"T2M": {}}}}, None])
def test_unexpected_response_shapes_raise_readable_errors(b):
    with pytest.raises(WeatherDataMissingError):
        CS.parse_climatology(b)


@pytest.mark.parametrize("session", [timeout_session(), network_session(), FakeSession(FakeResponse(500, {})), FakeSession(FakeResponse(403, {}))])
def test_service_failures_raise_not_fake_data(session):
    with pytest.raises(WeatherServiceError):
        CS.get_climatology(13.3, 77.1, session=session)


def test_invalid_coordinates_never_reach_the_network():
    s = FakeSession(FakeResponse(200, body()))
    with pytest.raises(Exception):
        CS.get_climatology(0, 0, session=s)
    assert s.calls == []


def test_retries_once_on_timeout_then_succeeds():
    import requests

    class Flaky:
        n = 0
        def get(self, url, params=None, timeout=None, headers=None):
            Flaky.n += 1
            if Flaky.n == 1:
                raise requests.Timeout("slow")
            return FakeResponse(200, body())
    assert CS.get_climatology(13.3, 77.1, session=Flaky()).temp_c[0] == 20.0 and Flaky.n == 2


def test_season_values_match_the_training_conventions():
    t = tuple(range(1, 13)); c = CS.Climatology(t, tuple([50.0] * 12), tuple(float(10 * m) for m in range(1, 13)))
    for season, months in SEASON_MONTHS.items():
        v = CS.season_values(c, season)
        assert v["temperature"] == round(sum(months) / len(months), 1)                        # mean temperature over the season's months
        assert v["rainfall"] == round(sum(10 * m for m in months) / len(months), 1)           # mean MONTHLY mm over those months
    assert CS.season_values(c, "kharif")["annual_rain_mm"] == sum(10 * m for m in range(1, 13))


def test_no_random_in_climate_module():
    src = open(CS.__file__, encoding="utf-8").read()
    assert "import random" not in src and "np.random" not in src and "numpy.random" not in src
