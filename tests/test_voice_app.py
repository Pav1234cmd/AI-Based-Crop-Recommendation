"""The farmer screen driven ONLY by (simulated) speech. Real microphones cannot run in CI, so recognised text is injected exactly where the browser
component would deliver it; everything after that - understanding, filling the form, running the recommendation, switching language - is real."""
import json
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.climate_service import Climatology, season_values
from src.i18n import ui_strings
from src.location_service import Location

APP = str(Path(__file__).resolve().parent.parent / "app.py")
_CLIM = Climatology((22, 24, 27, 28.5, 27.5, 25, 24, 24, 24.5, 24, 22.5, 21.5), (60,) * 12, (3, 5, 10, 45, 110, 80, 110, 140, 190, 160, 60, 15))   # synthetic
_SV = season_values(_CLIM, "kharif")
WEATHER = {"values": {k: _SV[k] for k in ("temperature", "humidity", "rainfall")}, "clim": _CLIM, "source": "test", "approximate": False, "annual_rain_mm": _SV["annual_rain_mm"]}
PLACE = {"en": "my farm is in Tumakuru", "kn": "ತುಮಕೂರಿನಲ್ಲಿ", "hi": "मेरा खेत तुमकुरु में है"}


def app(lang="en"):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["s_weather_override"] = WEATHER                      # no network in tests
    at.run()
    if lang != "en":
        at.sidebar.radio(key="lang_sel").set_value(lang).run()
    return at


def say(at, key, text, n):
    at.session_state["_test_voice_inject"] = {key: {"id": n, "text": text, "lang": "x"}}
    at.run()
    return at


def cards(at):
    return [m.value for m in at.markdown if 'class="card' in m.value]


def mics(at):
    return [json.loads(c.proto.json_args) for c in at.get("component_instance")]


def test_two_microphones_are_offered_in_the_farmers_language():
    for lang, code in (("en", "en-IN"), ("kn", "kn-IN"), ("hi", "hi-IN")):
        m = mics(app(lang))
        assert len(m) == 2 and all(x["mode"] == "listen" and x["lang"] == code for x in m)
        assert all(x["labels"]["tap"] and x["labels"]["denied"] and x["labels"]["no_voice"] is not None for x in m)


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_saying_the_place_sets_the_location(lang):
    at = say(app(lang), "v_place", PLACE[lang], 1)
    assert not at.exception
    assert at.session_state["s_loc"].label.startswith("Tumakuru") and at.session_state["s_loc"].latitude == pytest.approx(13.3379)
    assert any(PLACE[lang] in c.value for c in at.caption)                         # shows what was heard
    assert [b for b in at.button if b.key == "s_go"][0].disabled is False          # the farmer can now continue


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_saying_the_example_sentence_fills_the_form_and_shows_the_crops(lang):
    at = say(app(lang), "v_place", PLACE[lang], 1)
    at = say(at, "v_answers", ui_strings(lang)["v.example"], 2)
    assert not at.exception
    assert (at.session_state["s_season"], at.session_state["s_water"], at.session_state["s_unit"], at.session_state["s_area"], at.session_state["s_my_crop"]) \
        == ("kharif", "low", "acre", 2.0, "rice")
    assert len(cards(at)) == 3                                                     # 'show crops' was understood and executed
    assert any(ui_strings(lang)["v.slot.land"] in s.value for s in at.success)     # 'Understood: ...' summary


def test_show_crops_without_a_place_asks_for_the_place_first():
    at = say(app("en"), "v_answers", "kharif rain only show crops", 1)
    assert not cards(at) and any("tell me your place first" in w.value for w in at.warning)
    assert at.session_state["s_season"] == "kharif"                                # the other answers were still taken


def test_unintelligible_speech_gets_help_not_a_guess():
    at = say(app("en"), "v_answers", "hello how is the weather", 1)
    assert any("could not understand" in w.value and "kharif, rain only" in w.value for w in at.warning)
    assert not cards(at)                                                           # nothing was run on a guess


def test_a_place_that_cannot_be_found_is_reported():
    at = say(app("en"), "v_place", "zzzz qqqq", 1)                                 # sandbox has no network, so the online search also fails
    assert any("could not find that place" in w.value for w in at.warning) and "s_loc" not in at.session_state


@pytest.mark.parametrize("word,code", [("kannada", "kn"), ("हिंदी", "hi"), ("english", "en")])
def test_changing_language_by_voice(word, code):
    at = say(app("hi" if code == "en" else "en"), "v_answers", word, 1)
    assert not at.exception and at.session_state["lang_sel"] == code
    assert mics(at)[0]["lang"] == {"kn": "kn-IN", "hi": "hi-IN", "en": "en-IN"}[code]          # the microphone now listens in the new language


def test_saying_yes_confirms_the_place_shown():
    at = app("en")
    cands = [Location(13.3, 77.1, "Tumakuru, Karnataka, India", "geocoded"), Location(12.3, 76.6, "Mysuru, Karnataka, India", "geocoded")]
    at.session_state["s_cands"] = cands
    at.run()
    at.session_state["s_pick"] = 1
    at = say(at, "v_answers", "yes", 1)
    assert at.session_state["s_loc"].label.startswith("Mysuru")


def test_the_same_spoken_event_is_never_handled_twice():
    at = say(app("en"), "v_answers", "kharif", 7)
    at.radio(key="s_season").set_value("rabi"); at.run()                           # the farmer then taps another season...
    at = say(at, "v_answers", "kharif", 7)                                         # ...and the browser re-delivers the SAME event (same id)
    assert at.session_state["s_season"] == "rabi"
    at = say(at, "v_answers", "kharif", 8)                                         # a genuinely new utterance is applied
    assert at.session_state["s_season"] == "kharif"


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_results_come_with_a_read_aloud_button_in_the_right_language(lang):
    at = say(app(lang), "v_place", PLACE[lang], 1)
    at = say(at, "v_answers", ui_strings(lang)["v.example"], 2)
    at.run()                                                                       # a normal run (no new speech)
    speak = [m for m in mics(at) if m["mode"] == "speak"]
    assert len(speak) == 1 and speak[0]["lang"] == {"en": "en-IN", "kn": "kn-IN", "hi": "hi-IN"}[lang]
    text = speak[0]["text"]
    assert text and "{" not in text and ui_strings(lang)[f"crop.{at.session_state['s_result']['items'][0]['crop']}"] in text
    assert speak[0]["labels"]["listen"] == ui_strings(lang)["v.listen"] and speak[0]["labels"]["stop"] == ui_strings(lang)["v.stop"]


def test_typing_and_tapping_still_work_without_any_voice():
    at = app("en")
    at.session_state["s_loc"] = Location(13.34, 77.10, "Tumakuru, Karnataka, India", "geocoded")
    at.run()
    [b for b in at.button if b.key == "s_go"][0].click().run()
    assert not at.exception and len(cards(at)) == 3
