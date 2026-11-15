import pytest

from src.location_service import (GPSUnavailableError, GeocodingError, InvalidCoordinatesError, LocationNotFoundError,
                                  from_manual_coordinates, geocode, parse_gps_result, validate_coordinates)
from tests.fakes import FakeResponse, FakeSession, network_session, timeout_session

RESULTS = {"results": [
    {"name": "Baramati", "latitude": 18.15, "longitude": 74.58, "country": "India", "admin1": "Maharashtra", "admin2": "Pune", "population": 100},
    {"name": "Baramati", "latitude": 20.0, "longitude": 80.0, "country": "India", "admin1": "Odisha", "admin2": "Cuttack", "population": 5000}]}


@pytest.mark.parametrize("lat,lon", [(None, None), ("x", 1), (91, 0.5), (10, 181), (0, 0), (float("nan"), 5)])
def test_invalid_coordinates_raise(lat, lon):
    with pytest.raises(InvalidCoordinatesError):
        validate_coordinates(lat, lon)


def test_manual_coordinates_ok_and_india_flag():
    assert from_manual_coordinates("18.52", "73.86").in_india
    assert from_manual_coordinates(51.5, -0.1).region_notice()


@pytest.mark.parametrize("res", [None, {}, {"latitude": None, "longitude": None}])
def test_gps_unavailable_never_returns_zero_zero(res):
    with pytest.raises(GPSUnavailableError):
        parse_gps_result(res)


def test_gps_ok():
    loc = parse_gps_result({"latitude": 18.5, "longitude": 73.8, "accuracy": 12})
    assert (loc.latitude, loc.longitude, loc.source) == (18.5, 73.8, "gps")


def test_geocode_reranks_by_district_and_state():
    out = geocode("Baramati, Pune, Maharashtra", session=FakeSession(FakeResponse(200, RESULTS)))
    assert out[0].admin1 == "Maharashtra" and out[0].source == "geocoded"


def test_geocode_sends_country_restriction():
    s = FakeSession(FakeResponse(200, RESULTS)); geocode("Baramati", session=s)
    assert s.calls[0][1]["countryCode"] == "IN"
    s2 = FakeSession(FakeResponse(200, RESULTS)); geocode("Baramati", restrict_to_india=False, session=s2)
    assert "countryCode" not in s2.calls[0][1]


def test_geocode_not_found():
    with pytest.raises(LocationNotFoundError, match="No place named"):
        geocode("Zzzzzz", session=FakeSession(FakeResponse(200, {})))


def test_geocode_empty_query():
    with pytest.raises(LocationNotFoundError):
        geocode("   ")


@pytest.mark.parametrize("session", [timeout_session(), network_session(), FakeSession(FakeResponse(500, {}))])
def test_geocode_service_failures_are_translated(session):
    with pytest.raises(GeocodingError):
        geocode("Pune", session=session)
