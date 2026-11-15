"""Headless UI smoke tests (Streamlit AppTest) - no network, no GPS."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _filled_app(lang="en"):
    at = AppTest.from_file(APP, default_timeout=120).run()
    if lang != "en":
        at.sidebar.radio(key="lang_sel").set_value(lang).run()
    at.sidebar.radio(key="ui_mode").set_value("detailed").run()          # these tests exercise the DETAILED screen
    at.sidebar.radio(key="loc_method").set_value("latlon").run()
    at.sidebar.number_input(key="lat_in").set_value(18.5204)
    at.sidebar.number_input(key="lon_in").set_value(73.8567)
    at.sidebar.button(key="btn_coords").click().run()
    return at


def test_app_loads_without_exception():
    assert not AppTest.from_file(APP, default_timeout=120).run().exception


def test_missing_inputs_shown_in_checklist_and_button_disabled():
    at = _filled_app()
    ni = {w.label: w for w in at.sidebar.number_input}
    ni["Nitrogen (N)"].set_value(90); ni["Phosphorus (P)"].set_value(42); ni["Potassium (K)"].set_value(43); ni["Soil pH"].set_value(6.5)
    at.run()
    assert any("Still needed" in i.value and "Temperature" in i.value for i in at.info)
    assert [b for b in at.button if "Get crop recommendation" in b.label][0].disabled
    assert len(at.metric) == 0


def test_result_page_has_crop_guidance_tabs_and_fetch_all_button():
    at = _filled_app()
    assert any("Fetch weather, rainfall and soil" in b.label for b in at.button)
    nm = {w.label: w for w in at.main.number_input}
    nm["Temperature (°C)"].set_value(20.9); nm["Humidity (%)"].set_value(82.0); nm["Rainfall (mm/month, project convention)"].set_value(203.0)
    ni = {w.label: w for w in at.sidebar.number_input}
    ni["Nitrogen (N)"].set_value(90); ni["Phosphorus (P)"].set_value(42); ni["Potassium (K)"].set_value(43); ni["Soil pH"].set_value(6.5)
    at.run()
    [b for b in at.button if "Get crop recommendation" in b.label][0].click().run()
    assert not at.exception
    assert len(at.tabs) >= 4 + 5      # 4 guidance tabs + 5 organic-fertilizer method tabs


def _fill_and_recommend(at):
    at.number_input(key="temperature").set_value(20.9); at.number_input(key="humidity").set_value(82.0); at.number_input(key="rainfall").set_value(203.0)
    for k, v in (("n_in", 90), ("p_in", 42), ("k_in", 43)):
        at.sidebar.number_input(key=k).set_value(v)
    at.sidebar.number_input(key="ph_input").set_value(6.5)
    at.run()
    [b for b in at.button if b.disabled is False and "🌱" in b.label][0].click().run()
    return at


import re
import pytest


@pytest.mark.parametrize("lang,script", [("en", None), ("kn", re.compile(r"[\u0C80-\u0CFF]")), ("hi", re.compile(r"[\u0900-\u097F]"))])
def test_full_flow_in_every_language(lang, script):
    at = _fill_and_recommend(_filled_app(lang))
    assert not at.exception
    html_sections = " ".join(m.value for m in at.markdown if 'class="sec"' in m.value)
    assert all(f'<span class="n">{n}</span>' in html_sections for n in range(1, 11)), 'all 10 output sections must render'
    assert len(at.metric) == 0 and len(at.tabs) >= 9           # 4 guidance tabs + 5 fertilizer-method tabs rendered
    texts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [e.label for e in at.expander] + [t_.label for t_ in at.tabs]
    if script is not None:
        native = [x for x in texts if isinstance(x, str) and script.search(x)]
        assert len(native) >= 25, len(native)                  # whole page, incl. crop guidance, is in the chosen language
        assert not any(("Soil preparation" in x) for x in texts if isinstance(x, str))   # crop guidance is not left in English


def test_language_switch_keeps_inputs_and_results():
    at = _fill_and_recommend(_filled_app("en"))
    assert at.sidebar.number_input(key="n_in").value == 90
    at.sidebar.radio(key="lang_sel").set_value("kn").run()
    assert not at.exception
    assert at.sidebar.number_input(key="n_in").value == 90       # widget state survives a language change
    assert any("\u0c80" <= ch <= "\u0cff" for h in at.markdown for ch in h.value)


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_weather_only_flow_works_in_every_language(lang):
    """SoilGrids down / no soil values: the app must still recommend from location + weather."""
    at = _filled_app(lang)
    at.number_input(key="temperature").set_value(24.0); at.number_input(key="humidity").set_value(70.0); at.number_input(key="rainfall").set_value(120.0)
    at.run()
    btn = [b for b in at.button if "🌱" in b.label][0]
    assert not btn.disabled                                    # weather alone is enough to enable the button
    btn.click().run()
    assert not at.exception
    cards = [m.value for m in at.markdown if 'class="card' in m.value]
    assert len(cards) == 3
    assert any(c.value.startswith("🧭") for c in at.caption)  # the mode (weather only) is shown
    assert len(at.warning) >= 1                               # honest note: fewer inputs -> less specific
    # nothing left in English except crop-neutral technical text when a native language is chosen
    if lang != "en":
        assert not any("Fewer inputs were available" in w.value for w in at.warning)


def test_page_shows_no_python_object_dump():
    at = _filled_app("en")
    everything = " ".join(str(getattr(e, "value", "")) for e in list(at.markdown) + list(at.info) + list(at.success) + list(at.caption))
    assert "DeltaGenerator" not in everything and "_provided_cursor" not in everything


def _weather_and_soil(at):
    at.number_input(key="temperature").set_value(24.0); at.number_input(key="humidity").set_value(70.0); at.number_input(key="rainfall").set_value(120.0)
    at.number_input(key="annual_rain").set_value(900)
    for k, v in (("n_in", 80), ("p_in", 40), ("k_in", 40)):
        at.sidebar.number_input(key=k).set_value(v)
    at.sidebar.number_input(key="ph_input").set_value(6.4)
    at.run()


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_a_crop_the_farmer_names_is_always_shown_even_if_not_in_top3(lang):
    """Regression: a chosen crop used to appear nowhere unless the model happened to put it in its top 3."""
    at = _filled_app(lang)
    at.sidebar.selectbox(key="my_crop").set_value("chickpea").run()
    _weather_and_soil(at)
    [b for b in at.button if "🌱" in b.label][0].click().run()
    assert not at.exception
    top3 = [re.search(r'class="cn">[^ ]+ ([^<]+)<', m.value).group(1) for m in at.markdown if 'class="card' in m.value]
    assert len(top3) == 3
    secs = [m.value for m in at.markdown if 'class="sec"' in m.value]
    assert len(secs) == 11                                       # the extra "crops you asked about" section is present
    assert any("🎯" in sct for sct in secs)
    guidance_box = [b for b in at.selectbox if b.key.startswith("og_crop_")][0]
    shap_box = [b for b in at.selectbox if b.key.startswith("shap_crop_")][0]
    assert guidance_box.value == "chickpea" and shap_box.value == "chickpea"      # pre-selected for the farmer
    assert len(guidance_box.options) == 22 and len(shap_box.options) == 22        # ANY crop can be inspected


def test_preferred_crops_also_get_their_own_assessment():
    at = _filled_app("en")
    at.sidebar.multiselect(key="pref_crops").set_value(["banana", "mango"]).run()
    _weather_and_soil(at)
    [b for b in at.button if "🌱" in b.label][0].click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Banana: model rank" in text and "Mango: model rank" in text


def test_no_asked_section_when_no_crop_named():
    at = _filled_app("en")
    _weather_and_soil(at)
    [b for b in at.button if "🌱" in b.label][0].click().run()
    assert len([m for m in at.markdown if 'class="sec"' in m.value]) == 10


# ======================= SIMPLE (farmer) screen =======================
from src.climate_service import Climatology, season_values
from src.location_service import Location

_CLIM = Climatology((22, 24, 27, 28.5, 27.5, 25, 24, 24, 24.5, 24, 22.5, 21.5), (60, 52, 48, 55, 66, 76, 80, 81, 80, 78, 72, 66),
                    (3, 5, 10, 45, 110, 80, 110, 140, 190, 160, 60, 15))                  # SYNTHETIC climate for tests
_SV = season_values(_CLIM, "kharif")
_WEATHER = {"values": {k: _SV[k] for k in ("temperature", "humidity", "rainfall")}, "clim": _CLIM, "source": "test climate", "approximate": False,
            "annual_rain_mm": _SV["annual_rain_mm"]}
_LOC = Location(13.34, 77.10, "Tumakuru, Karnataka, India", "geocoded")


def _simple(lang="en", crop=None, water="low", with_location=True, weather=True, click=True):
    at = AppTest.from_file(APP, default_timeout=120)
    if with_location:
        at.session_state["s_loc"] = _LOC
    if weather:
        at.session_state["s_weather_override"] = _WEATHER                  # no network in tests
    at.run()
    if lang != "en":
        at.sidebar.radio(key="lang_sel").set_value(lang).run()
    at.radio(key="s_season").set_value("kharif"); at.radio(key="s_water").set_value(water)
    if crop:
        at.selectbox(key="s_my_crop").set_value(crop)
    at.run()
    if click:
        [b for b in at.button if b.key == "s_go"][0].click().run()
    return at


def _cards(at):
    return [m.value for m in at.markdown if 'class="card' in m.value]


def test_simple_screen_is_the_default_and_the_sidebar_is_minimal():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and at.sidebar.radio(key="ui_mode").value == "simple"
    assert len(at.sidebar.radio) == 2 and len(at.sidebar.number_input) == 0 and len(at.sidebar.selectbox) == 0      # only Language + Screen
    assert [b for b in at.button if b.key == "s_go"][0].disabled                                                       # needs a location first


@pytest.mark.parametrize("lang,script", [("en", None), ("kn", re.compile(r"[\u0C80-\u0CFF]")), ("hi", re.compile(r"[\u0900-\u097F]"))])
def test_farmer_flow_in_every_language(lang, script):
    at = _simple(lang, crop="rice", water="low")
    assert not at.exception
    cards = _cards(at)
    assert len(cards) == 3
    assert all("★" in c for c in cards)                                       # star rating, not numbers
    assert any("🗓" in c for c in cards)                                       # sowing time shown
    assert len([e for e in at.expander if "🌱" in e.label or "🌽" in e.label or "☁" in e.label or ":" in e.label]) >= 3   # a 'what to do' box per crop
    if script is not None:
        native = [m.value for m in at.markdown if script.search(m.value)]
        assert len(native) >= 8


def test_farmer_page_has_no_technical_jargon():
    at = _simple("en", crop="rice")
    texts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info] + [w.value for w in at.warning]
    body = " ".join(t for t in texts if "Want more technical details" not in t).lower()
    import re as _re
    for word in ("shap", "probabilit", "calibrat", "log loss", "f1", "naive bayes", "random forest", "cross-validation", "p25"):
        assert not _re.search(rf"(?<![a-z]){_re.escape(word)}(?![a-z])", body) or word == "probabilit", word      # whole words only ('shaping' is fine)
    assert "probabilit" not in body


def test_farmers_own_crop_gets_a_plain_verdict():
    rainfed = _simple("en", crop="rice", water="low")
    text = " ".join(m.value for m in rainfed.markdown)
    assert "Your crop: Rice" in text and "Not suitable for your farm now" in text and "Main problem: rain / water" in text
    irrigated = _simple("en", crop="rice", water="high")
    assert "Not suitable for your farm now" not in " ".join(m.value for m in irrigated.markdown)


def test_no_location_no_results_and_clear_hint():
    at = _simple(with_location=False, click=False)
    assert any("Please tell us where your farm is" in i.value for i in at.info)
    assert [b for b in at.button if b.key == "s_go"][0].disabled and not _cards(at)


def test_soil_values_are_optional_and_change_the_mode_message():
    weather_only = _simple("en")
    assert any("weather of your area only" in i.value for i in weather_only.info)
    at = _simple("en", click=False)
    at.number_input(key="s_n").set_value(80); at.number_input(key="s_p").set_value(40); at.number_input(key="s_k").set_value(40); at.number_input(key="s_ph").set_value(6.4)
    [b for b in at.button if b.key == "s_go"][0].click().run()
    assert not at.exception and not any("weather of your area only" in i.value for i in at.info) and len(_cards(at)) == 3


def test_manual_weather_box_appears_when_automatic_weather_fails_and_works():
    at = _simple(weather=False, click=False)
    at.session_state["s_need_manual"] = True            # state after an automatic lookup failure (the live call is not made in tests)
    at.run()
    assert any("could not get the weather" in w.value.lower() for w in at.warning)
    at.number_input(key="s_mt").set_value(25.0); at.number_input(key="s_mh").set_value(70.0); at.number_input(key="s_mr").set_value(120.0)
    at.run()
    [b for b in at.button if b.key == "s_go"][0].click().run()
    assert not at.exception and len(_cards(at)) == 3
    assert any("Approximate" in w.value for w in at.warning)          # honest note: typed values -> no monthly climate


def test_language_switch_keeps_the_farmer_result():
    at = _simple("en")
    first = [re.sub(r"<[^>]+>", "", c) for c in _cards(at)]
    at.sidebar.radio(key="lang_sel").set_value("hi").run()
    assert not at.exception and len(_cards(at)) == 3
    assert any(re.search(r"[\u0900-\u097F]", c) for c in _cards(at)) and first


def test_detailed_screen_is_still_available_from_the_simple_one():
    at = _simple("en")
    at.sidebar.radio(key="ui_mode").set_value("detailed").run()
    assert not at.exception and any("Location" in h for h in [m.value for m in at.markdown if 'class="sec"' in m.value])
    assert len(at.sidebar.number_input) >= 4                                # the technical inputs are back
