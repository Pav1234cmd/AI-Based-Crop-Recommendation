import pytest

from src import soil_service as S
from tests.fakes import FakeResponse, FakeSession, network_session, timeout_session


def sg_body(ph_vals=(65, 66, 68), n_vals=(300, 250, 200), d=10, nd=100):
    def layer(name, vals, df, target):
        return {"name": name, "unit_measure": {"d_factor": df, "target_units": target},
                "depths": [{"range": {"top_depth": t, "bottom_depth": b}, "label": f"{t}-{b}cm", "values": {"mean": v}}
                           for (t, b), v in zip([(0, 5), (5, 15), (15, 30)], vals)]}
    return {"properties": {"layers": [layer("phh2o", ph_vals, d, "-"), layer("nitrogen", n_vals, nd, "g/kg")]}}


def test_soilgrids_ph_uses_reported_dfactor_and_thickness_weights():
    info = S.get_soilgrids_info(18.5, 73.8, session=FakeSession(FakeResponse(200, sg_body())))
    assert info.ph == round((6.5 * 5 + 6.6 * 10 + 6.8 * 15) / 30, 2)
    assert info.nitrogen_units == "g/kg" and "NOT the 'N' value" in info.nitrogen_note and "phosphorus or potassium" in info.p_k_note


def test_missing_dfactor_refuses_to_guess_units():
    b = sg_body(); b["properties"]["layers"][0]["unit_measure"] = {}
    with pytest.raises(S.SoilDataUnavailableError):
        S.get_soilgrids_info(18.5, 73.8, session=FakeSession(FakeResponse(200, b)))


def test_null_values_mean_no_data():
    b = sg_body(ph_vals=(None, None, None), n_vals=(None, None, None))
    with pytest.raises(S.SoilDataUnavailableError, match="no soil data"):
        S.get_soilgrids_info(18.5, 73.8, session=FakeSession(FakeResponse(200, b)))


def test_implausible_ph_rejected():
    with pytest.raises(S.SoilDataUnavailableError):
        S.get_soilgrids_info(18.5, 73.8, session=FakeSession(FakeResponse(200, sg_body(ph_vals=(200, 200, 200)))))


@pytest.mark.parametrize("session", [timeout_session(), network_session(), FakeSession(FakeResponse(503, {})), FakeSession(FakeResponse(200, None, bad_json=True))])
def test_service_failures_raise_readable_error(session):
    with pytest.raises(S.SoilServiceError, match="manually"):
        S.get_soilgrids_info(18.5, 73.8, session=session, retry_wait=0)


@pytest.mark.parametrize("args", [(-1, 1, 1, 6), (1, 1, 1, 15), (1, 1, 1, -2), ("a", 1, 1, 6), (1, None, 1, 6), (1, 1, 1, float("nan"))])
def test_invalid_manual_soil_rejected(args):
    with pytest.raises(S.SoilInputError):
        S.validate_manual_soil(*args)


def test_valid_manual_soil_and_ph_resolution():
    assert S.validate_manual_soil(90, 40, 40, 6.5).ph == 6.5
    assert S.resolve_ph(6.0, 7.0, True) == (6.0, "manual (farmer-entered / overridden)")   # manual wins
    assert S.resolve_ph(None, 7.0, True)[0] == 7.0
    with pytest.raises(S.SoilInputError):
        S.resolve_ph(None, 7.0, False)
    with pytest.raises(S.SoilInputError):
        S.resolve_ph(None, None, True)


def test_npk_unit_note_does_not_assert_units():
    assert "not established" in S.NPK_UNIT_NOTE


def test_soilgrids_retries_once_on_timeout_then_succeeds():
    class Flaky:
        def __init__(self): self.n = 0
        def get(self, url, params=None, timeout=None, headers=None):
            self.n += 1
            if self.n == 1:
                import requests; raise requests.Timeout("slow")
            return FakeResponse(200, sg_body())
    f = Flaky()
    info = S.get_soilgrids_info(18.5, 73.8, session=f, retry_wait=0)
    assert f.n >= 2 and info.ph is not None        # first pH attempt timed out, retry succeeded


def test_soilgrids_does_not_retry_client_errors_and_default_timeout_is_longer():
    import inspect
    s = FakeSession(FakeResponse(404, {}))
    with pytest.raises(S.SoilServiceError):
        S.get_soilgrids_info(18.5, 73.8, session=s, retry_wait=0)
    assert len(s.calls) == 1
    assert inspect.signature(S.get_soilgrids_info).parameters["timeout"].default >= 40


def test_nitrogen_failure_does_not_break_ph():
    """pH is the only value the model can use; the optional nitrogen (context) request failing must not fail the lookup."""
    import requests

    class PhOnly:
        def __init__(self): self.props = []
        def get(self, url, params=None, timeout=None, headers=None):
            self.props.append(params["property"])
            if params["property"] == ["nitrogen"]:
                raise requests.Timeout("slow")
            b = sg_body(); b["properties"]["layers"] = [l for l in b["properties"]["layers"] if l["name"] == "phh2o"]
            return FakeResponse(200, b)
    s = PhOnly()
    info = S.get_soilgrids_info(18.5, 73.8, session=s, retry_wait=0)
    assert info.ph is not None and info.nitrogen_total is None
    assert s.props[0] == ["phh2o"]                  # pH is requested first and alone


def test_ph_request_failure_is_reported_even_if_nitrogen_would_work():
    with pytest.raises(S.SoilServiceError, match="manually"):
        S.get_soilgrids_info(18.5, 73.8, session=timeout_session(), retry_wait=0)


def test_429_rate_limit_is_retried():
    class Limited:
        def __init__(self): self.n = 0
        def get(self, url, params=None, timeout=None, headers=None):
            self.n += 1
            return FakeResponse(429, {}) if self.n == 1 else FakeResponse(200, sg_body())
    l = Limited()
    assert S.get_soilgrids_info(18.5, 73.8, session=l, retry_wait=0).ph is not None
