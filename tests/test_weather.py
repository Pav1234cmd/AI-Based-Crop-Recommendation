from datetime import date

import pytest

from src import weather_service as W
from tests.fakes import FakeResponse, FakeSession, network_session, timeout_session

OWM_OK = {"main": {"temp": 27.3, "humidity": 64}, "name": "Pune", "dt": 1700000000}


def test_missing_api_key_raises_clear_error():
    with pytest.raises(W.MissingAPIKeyError, match="OPENWEATHER_API_KEY"):
        W.get_api_key({})
    with pytest.raises(W.MissingAPIKeyError):
        W.get_api_key({"OPENWEATHER_API_KEY": "your_key_here"})


def test_current_weather_parsed():
    w = W.get_current_weather(18.5, 73.8, api_key="k", session=FakeSession(FakeResponse(200, OWM_OK)))
    assert (w.temperature_c, w.humidity_pct, w.place_name) == (27.3, 64.0, "Pune") and "Instantaneous" in w.note


def test_key_is_sent_but_never_in_error_messages():
    s = FakeSession(FakeResponse(401, {"cod": 401}))
    with pytest.raises(W.WeatherServiceError) as e:
        W.get_current_weather(18.5, 73.8, api_key="SECRET123", session=s)
    assert "SECRET123" not in str(e.value) and s.calls[0][1]["appid"] == "SECRET123"


@pytest.mark.parametrize("session", [timeout_session(), network_session(), FakeSession(FakeResponse(429, {})), FakeSession(FakeResponse(500, {}))])
def test_failures_raise_not_fake_data(session):
    with pytest.raises(W.WeatherServiceError):
        W.get_current_weather(18.5, 73.8, api_key="k", session=session)


def test_missing_fields_raise():
    with pytest.raises(W.WeatherDataMissingError):
        W.get_current_weather(18.5, 73.8, api_key="k", session=FakeSession(FakeResponse(200, {"main": {}})))


def test_invalid_coordinates_rejected_before_request():
    s = FakeSession(FakeResponse(200, OWM_OK))
    with pytest.raises(Exception):
        W.get_current_weather(0, 0, api_key="k", session=s)
    assert s.calls == []


def _archive(months_values: dict, years=(2021, 2022)):
    """Daily series where every day of month m has value months_values[m] (mm/day)."""
    import calendar
    times, vals = [], []
    for y in years:
        for m in range(1, 13):
            for d in range(1, calendar.monthrange(y, m)[1] + 1):
                times.append(f"{y}-{m:02d}-{d:02d}"); vals.append(months_values.get(m, 0.0))
    return {"daily": {"time": times, "precipitation_sum": vals}}


def test_rainfall_climatology_math():
    body = _archive({6: 10.0, 7: 5.0})
    r = W.get_rainfall_climatology(18.5, 73.8, [6, 7], years=2, session=FakeSession(FakeResponse(200, body)), today=date(2023, 3, 1))
    assert r.years == (2021, 2022)
    assert r.mean_monthly_mm == round((10 * 30 + 5 * 31) / 2, 1) and "undocumented" in r.convention


def test_rainfall_requests_last_complete_years_only():
    s = FakeSession(FakeResponse(200, _archive({6: 1.0})))
    W.get_rainfall_climatology(18.5, 73.8, [6], years=2, session=s, today=date(2026, 10, 3))
    assert s.calls[0][1]["start_date"] == "2024-01-01" and s.calls[0][1]["end_date"] == "2025-12-31"


def test_rainfall_with_too_many_gaps_raises():
    body = _archive({6: 1.0}); body["daily"]["precipitation_sum"] = [None] * len(body["daily"]["time"])
    with pytest.raises(W.WeatherDataMissingError):
        W.get_rainfall_climatology(18.5, 73.8, [6], years=2, session=FakeSession(FakeResponse(200, body)), today=date(2023, 3, 1))


def test_rainfall_service_failure_raises():
    with pytest.raises(W.WeatherServiceError):
        W.get_rainfall_climatology(18.5, 73.8, [6], session=timeout_session())


def test_seasons_cover_year_without_overlap():
    allm = sum((W.months_for(s) for s in ("kharif", "rabi", "zaid")), [])
    assert sorted(allm) == list(range(1, 13))


def test_no_random_in_weather_module():
    src = open(W.__file__, encoding="utf-8").read()
    assert "import random" not in src and "numpy.random" not in src and "np.random" not in src


OM_OK = {"current": {"time": "2026-10-03T10:00", "temperature_2m": 28.5, "relative_humidity_2m": 71}}


def test_openmeteo_current_weather_parsed():
    w = W.get_current_weather_openmeteo(18.5, 73.8, session=FakeSession(FakeResponse(200, OM_OK)))
    assert (w.temperature_c, w.humidity_pct) == (28.5, 71.0) and "Open-Meteo" in w.source


def test_openmeteo_missing_fields_raise():
    with pytest.raises(W.WeatherDataMissingError):
        W.get_current_weather_openmeteo(18.5, 73.8, session=FakeSession(FakeResponse(200, {"current": {}})))


def test_auto_without_key_uses_openmeteo_and_says_so(monkeypatch):
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    s = FakeSession(FakeResponse(200, OM_OK))
    w, notes = W.get_current_weather_auto(18.5, 73.8, session=s)
    assert "open-meteo" in s.calls[0][0] and w.temperature_c == 28.5 and any("No OpenWeatherMap key" in n for n in notes)


def test_auto_with_key_prefers_openweathermap():
    s = FakeSession(FakeResponse(200, OWM_OK))
    w, notes = W.get_current_weather_auto(18.5, 73.8, api_key="k", session=s)
    assert "openweathermap" in s.calls[0][0] and w.place_name == "Pune" and notes == []


def test_auto_falls_back_when_owm_key_rejected():
    class Two:
        def __init__(self): self.urls = []
        def get(self, url, params=None, timeout=None, headers=None):
            self.urls.append(url)
            return FakeResponse(401, {}) if "openweathermap" in url else FakeResponse(200, OM_OK)
    t = Two()
    w, notes = W.get_current_weather_auto(18.5, 73.8, api_key="bad", session=t)
    assert len(t.urls) == 2 and "Open-Meteo" in w.source and any("OpenWeatherMap unavailable" in n for n in notes)


def test_auto_raises_when_all_sources_fail(monkeypatch):
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    with pytest.raises(W.WeatherServiceError):
        W.get_current_weather_auto(18.5, 73.8, session=timeout_session())


def test_annual_total_is_mean_of_complete_yearly_sums():
    body = _archive({6: 10.0, 7: 5.0}, years=(2021, 2022, 2023))
    r = W.get_rainfall_climatology(18.5, 73.8, [6, 7], years=3, session=FakeSession(FakeResponse(200, body)), today=date(2024, 3, 1))
    assert r.annual_total_mm == 10 * 30 + 5 * 31          # June 30 days x 10 + July 31 days x 5, same every year


def test_annual_total_unavailable_when_years_incomplete():
    body = _archive({6: 10.0}, years=(2021, 2022))
    r = W.get_rainfall_climatology(18.5, 73.8, [6], years=2, session=FakeSession(FakeResponse(200, body)), today=date(2023, 3, 1))
    assert r.annual_total_mm is None                       # fewer than 3 complete years -> not reported
