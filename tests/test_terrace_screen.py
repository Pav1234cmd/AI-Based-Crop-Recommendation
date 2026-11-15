"""The dedicated Terrace Farming screen: a SIMPLE level for farmers and a DETAILED level for students / experts."""
import re
import unicodedata
from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import organic_guidance as og
from src.i18n import t, translate_kb, ui_strings
from src.ranking import LAND_SLOPES, load_crop_traits, load_weights, slope_assessment
from src.terrace import PHASES, build_terrace_speech, crop_groups, default_phase, suitability_matrix, weight_table

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TRAITS, CFG = load_crop_traits(), load_weights()
SCRIPT = {"kn": re.compile(r"[\u0C80-\u0CFF]"), "hi": re.compile(r"[\u0900-\u097F]")}


# ------------------------------------------------------------------------------------------------ logic
@pytest.mark.parametrize("month,phase", [(1, "dry_season"), (2, "dry_season"), (3, "before_rains"), (5, "before_rains"), (6, "heavy_rain"), (9, "heavy_rain"),
                                         (10, "after_rains"), (11, "after_rains"), (12, "dry_season")])
def test_default_phase_by_month(month, phase):
    assert default_phase(date(2026, month, 15)) == phase and phase in PHASES


@pytest.mark.parametrize("land", LAND_SLOPES)
def test_crop_groups_partition_all_crops(land):
    g = crop_groups(land)
    flat = g["good"] + g["care"] + g["avoid"]
    assert sorted(flat) == sorted(TRAITS) and len(flat) == len(set(flat))


def test_crop_groups_follow_the_slope_scores():
    assert crop_groups("flat")["care"] == [] and crop_groups("flat")["avoid"] == []
    steep = crop_groups("steep")
    assert set(steep["care"]) == {"coffee", "apple", "orange", "mango"} and "maize" in steep["avoid"] and "rice" in steep["avoid"]
    terraced = crop_groups("steep_terraced")
    assert "rice" in terraced["good"] and "coffee" in terraced["good"] and "maize" in terraced["care"] and terraced["avoid"] == []
    scores = [slope_assessment(c, "steep")["score"] for c in steep["avoid"]]
    assert scores == sorted(scores, reverse=True)                                         # best first inside a group


def test_terraces_never_make_a_land_type_worse():
    for crop in TRAITS:
        assert slope_assessment(crop, "steep_terraced")["score"] >= slope_assessment(crop, "steep")["score"]


def test_suitability_matrix_equals_the_configuration():
    m = suitability_matrix()
    assert m.shape == (22, 5) and list(m.columns) == ["slope_class", *LAND_SLOPES]
    assert (m["flat"] == 1.0).all()
    for crop, row in m.iterrows():
        for land in LAND_SLOPES:
            assert row[land] == CFG["slope"]["scores"][TRAITS[crop]["slope_class"]][land] if land != "flat" else row[land] == 1.0


def test_weight_table_is_in_percent_and_matches_the_yaml():
    w = weight_table()
    assert sum(w.values()) == pytest.approx(100.0) and set(w) == set(CFG["weights"])
    assert w["slope"] == pytest.approx(100 * CFG["weights"]["slope"] / sum(CFG["weights"].values()))


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
@pytest.mark.parametrize("land", ["flat", "steep_terraced", "steep"])
def test_terrace_speech_script(lang, land):
    T = lambda k, **kw: t(k, lang, **kw)
    crop_name = lambda c: T(f"crop.{c}")
    kb = translate_kb(og.terrace_guide(), lang)
    groups = crop_groups(land)
    text = build_terrace_speech(T, kb, land, "heavy_rain", groups, crop_name)
    assert "{" not in text and not any(unicodedata.category(ch) in ("So", "Sk") for ch in text)
    assert T(f"landname.{land}") in text and kb["seasonal"]["heavy_rain"][0].rstrip(".।") in text and kb["disclaimer"][:20] in text
    assert (crop_name("coffee") in text) == (land != "flat")                              # crop list only for sloping land
    lead = {"flat": None, "steep_terraced": "tr.say.crops", "steep": "tr.say.care"}[land]     # 'suit your land' when something is good, else 'possible with care'
    if lead:
        assert T(lead, crops="X").split("X")[0].strip() in text
    other = "tr.say.care" if land == "steep_terraced" else "tr.say.crops"
    assert land == "flat" or T(other, crops="X").split("X")[0].strip() not in text
    if lang != "en":
        assert len(SCRIPT[lang].findall(text)) > 80


# ------------------------------------------------------------------------------------------------ screens
def terrace_app(lang="en", level="simple"):
    at = AppTest.from_file(APP, default_timeout=120).run()
    if lang != "en":
        at.sidebar.radio(key="lang_sel").set_value(lang).run()
    at.sidebar.radio(key="ui_mode").set_value("terrace").run()
    if level != "simple":
        at.radio(key="tr_level").set_value(level).run()
    return at


def todo(at):
    return [re.sub(r"<[^>]+>", "", m.value).replace("✅", "").strip() for m in at.markdown if 'class="todo"' in m.value]


def comps(at):
    import json
    return [json.loads(c.proto.json_args) for c in at.get("component_instance")]


def test_terrace_farming_is_a_screen_next_to_simple_gardening_and_detailed():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert at.sidebar.radio(key="ui_mode").options == ["Simple (for farmers)", "⛰ Terrace farming", "🏡 Terrace gardening", "Detailed (students / experts)"]
    assert at.sidebar.radio(key="ui_mode").value == "Simple (for farmers)" or at.session_state["ui_mode"] == "simple"


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_farmers_level_shows_the_checklist_crops_and_mistakes(lang):
    at = terrace_app(lang)
    assert not at.exception and at.radio(key="tr_level").value == "simple"
    ui = ui_strings(lang)
    at.radio(key="s_slope").set_value("steep_terraced"); at.radio(key="tr_phase").set_value("heavy_rain"); at.run()
    kb = translate_kb(og.terrace_guide(), lang)
    assert todo(at) == kb["seasonal"]["heavy_rain"]                                       # the "do this now" list is exactly the guide's list for that time of year
    groups = [m.value for m in at.markdown if 'class="grp' in m.value]
    assert len(groups) == 3 and ui["tr.good"] in groups[0] and ui["tr.care"] in groups[1] and ui["tr.avoid"] in groups[2]
    assert ui["crop.rice"] in groups[0] and ui["crop.maize"] in groups[1]                # rice good, maize 'needs care' on terraces
    text = " ".join(w.value for w in at.markdown)
    assert all(x in text for x in kb["mistakes"])
    if lang != "en":
        assert len([m for m in at.markdown if SCRIPT[lang].search(m.value)]) >= 8


def test_phase_defaults_to_the_season_and_each_phase_has_its_own_actions():
    at = terrace_app("en")
    assert at.radio(key="tr_phase").value == default_phase() or at.session_state["tr_phase"] == default_phase()
    lists = []
    for ph in PHASES:
        at.radio(key="tr_phase").set_value(ph).run()
        lists.append(tuple(todo(at)))
    assert len(set(lists)) == 4 and all(lists)


def test_flat_land_shows_a_reassurance_instead_of_groups():
    at = terrace_app("en")
    at.radio(key="s_slope").set_value("flat").run()
    assert not [m for m in at.markdown if 'class="grp' in m.value]
    assert any("no crop is held back by slope" in s.value for s in at.success)


def test_farmers_level_has_no_technical_jargon():
    at = terrace_app("en")
    at.radio(key="s_slope").set_value("steep").run()
    import re as _re
    body = _re.sub(r"<style>.*?</style>", "", " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]), flags=_re.S).lower()
    for word in ("weight", "slope class", "config", "yaml", "assumption", "score", "shap", "probabilit"):
        assert word not in body, word


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_voice_sets_the_land_type_on_the_terrace_screen(lang):
    at = terrace_app(lang)
    at.session_state["_test_voice_inject"] = {"v_terrace": {"id": 1, "text": ui_strings(lang)["tr.example"], "lang": "x"}}
    at.run()
    assert not at.exception and at.radio(key="s_slope").value == "steep_terraced"
    assert any(ui_strings(lang)["landname.steep_terraced"] in s.value for s in at.success)


def test_unintelligible_speech_gets_help():
    at = terrace_app("en")
    at.session_state["_test_voice_inject"] = {"v_terrace": {"id": 1, "text": "hello there", "lang": "x"}}
    at.run()
    assert any("could not understand" in w.value and "steep hill with terraces" in w.value for w in at.warning)


@pytest.mark.parametrize("lang,code", [("en", "en-IN"), ("kn", "kn-IN"), ("hi", "hi-IN")])
def test_a_microphone_and_a_read_aloud_button_are_offered_in_the_farmers_language(lang, code):
    at = terrace_app(lang)
    at.radio(key="s_slope").set_value("steep").run()
    c = comps(at)
    assert [x["mode"] for x in c] == ["listen", "speak"] and all(x["lang"] == code for x in c)
    assert ui_strings(lang)["landname.steep"] in c[1]["text"] and ui_strings(lang)["tr.say.care"].split("{")[0].strip() in c[1]["text"]


def test_find_crops_button_goes_to_the_crop_screen_and_keeps_the_land_type():
    at = terrace_app("en")
    at.radio(key="s_slope").set_value("steep_terraced").run()
    at.button(key="tr_find").click().run()
    assert not at.exception and at.session_state["ui_mode"] == "simple"
    assert at.radio(key="s_slope").value == "steep_terraced"                              # carried over to the crop screen
    assert any(t_.label == ui_strings("en")["s.slope_q"] for t_ in at.radio)


def test_land_type_chosen_on_the_crop_screen_is_still_there_on_the_terrace_screen():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.radio(key="s_slope").set_value("gentle").run()
    at.sidebar.radio(key="ui_mode").set_value("terrace").run()
    assert at.radio(key="s_slope").value == "gentle"
    at.sidebar.radio(key="ui_mode").set_value("simple").run()
    assert at.radio(key="s_slope").value == "gentle"


def test_language_switch_keeps_the_terrace_choices():
    at = terrace_app("en")
    at.radio(key="s_slope").set_value("steep"); at.radio(key="tr_phase").set_value("after_rains"); at.run()
    at.sidebar.radio(key="lang_sel").set_value("kn").run()
    assert not at.exception and at.radio(key="s_slope").value == "steep" and at.radio(key="tr_phase").value == "after_rains"


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_detailed_level_has_every_tab_in_the_language(lang):
    at = terrace_app(lang, "detailed")
    assert not at.exception
    ui = ui_strings(lang)
    assert [x.label for x in at.tabs] == [ui[f"trd.tab.{k}"] for k in ("concept", "types", "crops", "calendar", "organic", "model", "limits")]


def test_detailed_level_matrix_weights_and_whatif_match_the_configuration():
    at = terrace_app("en", "detailed")
    frames = [d.value for d in at.dataframe]
    matrix = next(f for f in frames if len(f) == 22)
    assert list(matrix.columns)[1:] == ["flat land", "a gentle slope", "a steep hill with terraces", "a steep hill without terraces"]
    assert matrix.loc["Maize", "a steep hill without terraces"] == pytest.approx(CFG["slope"]["scores"]["slope_sensitive"]["steep"])
    weights = next(f for f in frames if "Weight (%)" in list(f.columns))
    assert weights["Weight (%)"].sum() == pytest.approx(100.0, abs=0.3) and len(weights) == 6
    at.selectbox(key="trd_crop").set_value("coffee").run()
    at.selectbox(key="trd_land2").set_value("steep").run()
    a = slope_assessment("coffee", "steep")
    assert any(f"Slope score: {a['score']:.1f}" in s.value and "needs care" in s.value for s in at.success)
    assert any(f"{weight_table()['slope']:.1f}%" in c.value for c in at.caption)


def test_detailed_level_states_its_assumptions_and_sources():
    at = terrace_app("en", "detailed")
    text = " ".join(m.value for m in at.markdown)
    assert "not measured facts" in text and "has not been reviewed by an expert" in text
    assert sum("(https://" in m.value or "(http" in m.value for m in at.markdown) >= 3        # general references listed
    assert any(len(f) >= 4 and "Time of year" in list(f.columns) for f in [d.value for d in at.dataframe])   # seasonal calendar
