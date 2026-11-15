import json
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config as C
from src import organic_guidance as og
from src.climate_service import Climatology, season_values
from src.i18n import ui_strings
from src.location_service import Location
from src.prediction import RecommenderSet
from src.ranking import FarmerProfile, LAND_SLOPES, load_crop_traits, load_weights, rank_candidates, slope_assessment
from src.simple_flow import build_simple_result
from src.voice import build_speech
from src.voice_intents import parse_answers

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CLASSES = ("slope_tolerant", "terrace_friendly", "slope_sensitive")


# ------------------------------------------------------------------------------------------ knowledge base
def _texts(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k not in ("_meta", "sources"):
                yield from _texts(v)
    elif isinstance(o, list):
        for v in o:
            yield from _texts(v)
    elif isinstance(o, str):
        yield o


def test_terrace_guide_has_every_section():
    kb = og.terrace_guide()
    assert set(kb) >= {"intro", "types", "principles", "land_levels", "crop_classes", "seasonal", "organic", "mistakes", "advantages", "limitations", "disclaimer"}
    assert set(kb["land_levels"]) == set(LAND_SLOPES) and set(kb["crop_classes"]) == set(CLASSES)
    assert set(kb["seasonal"]) == {"before_rains", "heavy_rain", "after_rains", "dry_season"}
    assert len(kb["types"]) >= 4 and all(t["name"] and t["what"] for t in kb["types"])


def test_terrace_guide_invents_no_numbers_or_dimensions():
    """Qualitative guidance only: no slope percentages, degrees, spacings, heights or costs."""
    for text in _texts(og.terrace_guide()):
        assert not re.search(r"\d", text), text
        assert not re.search(r"(?i)\b(degree|percent|metre|meter|centimet|feet|rupee)", text), text


def test_terrace_guide_states_it_is_unreviewed_and_points_to_local_experts():
    kb = og.terrace_guide()
    assert "not reviewed" in kb["_meta"]["status"].lower() and "officer" in kb["disclaimer"].lower()
    assert "assumption" in kb["_meta"]["crop_classes_note"].lower()


@pytest.mark.parametrize("lang", ["kn", "hi"])
def test_terrace_guide_is_fully_translated(lang):
    from src.i18n import translate_kb
    script = re.compile(r"[\u0C80-\u0CFF]" if lang == "kn" else r"[\u0900-\u097F]")
    kb = translate_kb(og.terrace_guide(), lang)
    assert all(script.search(t) for t in _texts(kb))


def test_every_crop_has_a_slope_class_and_all_classes_are_used():
    traits = load_crop_traits()
    assert all(t["slope_class"] in CLASSES for t in traits.values())
    assert {t["slope_class"] for t in traits.values()} == set(CLASSES)
    assert all(traits[c]["slope_class"] == "slope_tolerant" for c in ("coffee", "apple", "orange", "mango"))
    assert traits["rice"]["slope_class"] == "terrace_friendly" and traits["maize"]["slope_class"] == "slope_sensitive"


# ------------------------------------------------------------------------------------------ scoring table
def test_slope_scores_are_sensible():
    cfg = load_weights()
    sc = cfg["slope"]["scores"]
    assert set(cfg["slope"]["levels"]) == set(LAND_SLOPES) and set(sc) == set(CLASSES)
    for cls in CLASSES:
        row = [sc[cls][x] for x in LAND_SLOPES]
        assert row[0] == 1.0 and all(0 <= v <= 1 for v in row)
        assert row[2] >= row[3]                                                    # terraces never score worse than the same slope without them
        assert row[0] >= row[1] >= row[3]
    for land in LAND_SLOPES:                                                        # tree crops >= terrace-suited >= erosion-prone, on every land type
        assert sc["slope_tolerant"][land] >= sc["terrace_friendly"][land] >= sc["slope_sensitive"][land]
    assert cfg["weights"]["slope"] > 0


@pytest.mark.parametrize("crop,land,bucket", [("maize", "flat", "flat"), ("maize", "steep", "poor"), ("maize", "steep_terraced", "care"), ("coffee", "steep", "care"),
                                             ("rice", "steep_terraced", "fine"), ("coffee", "steep_terraced", "fine"), ("rice", "gentle", "fine")])
def test_slope_buckets(crop, land, bucket):
    assert slope_assessment(crop, land)["bucket"] == bucket


def test_unknown_crop_slope_is_neutral_not_guessed():
    assert slope_assessment("quinoa", "steep")["bucket"] == "unknown"


# ------------------------------------------------------------------------------------------ ranking
CANDS = [{"rank": 1, "crop": "maize", "probability": 0.5}, {"rank": 2, "crop": "coffee", "probability": 0.5}, {"rank": 3, "crop": "rice", "probability": 0.5}]


def order(land, cfg=None):
    return [r["crop"] for r in rank_candidates(CANDS, FarmerProfile(1.0, "high", "kharif", [], [], land), cfg=cfg)]


def test_flat_land_changes_nothing():
    flat = rank_candidates(CANDS, FarmerProfile(1.0, "high", "kharif", [], [], "flat"))
    assert len({round(r["farmer_fit_score"], 9) for r in flat}) == 1               # equal inputs -> equal scores; slope adds nothing
    assert [r["crop"] for r in flat] == ["maize", "coffee", "rice"]                # ML order kept


def test_a_steep_hillside_moves_tree_crops_up_and_row_crops_down():
    assert order("steep") == ["coffee", "rice", "maize"]
    assert order("steep_terraced")[0] == "coffee" and order("steep_terraced")[-1] == "maize"
    scores = {r["crop"]: r["farmer_fit_score"] for r in rank_candidates(CANDS, FarmerProfile(1.0, "high", "kharif", [], [], "steep"))}
    scores_t = {r["crop"]: r["farmer_fit_score"] for r in rank_candidates(CANDS, FarmerProfile(1.0, "high", "kharif", [], [], "steep_terraced"))}
    assert scores_t["maize"] > scores["maize"]                                      # building terraces helps an erosion-prone crop


def test_slope_weight_zero_switches_the_effect_off():
    import copy
    cfg = copy.deepcopy(load_weights()); cfg["weights"]["slope"] = 0.0
    assert len({round(r["farmer_fit_score"], 9) for r in rank_candidates(CANDS, FarmerProfile(1.0, "high", "kharif", [], [], "steep"), cfg=cfg)}) == 1


def test_invalid_land_slope_is_rejected():
    with pytest.raises(ValueError, match="Land slope"):
        rank_candidates(CANDS, FarmerProfile(1.0, "high", "kharif", [], [], "mountain"))


def test_slope_reason_is_explained_in_every_language():
    for lang in ("en", "kn", "hi"):
        ui = ui_strings(lang)
        for land in LAND_SLOPES:
            for r in rank_candidates(CANDS, FarmerProfile(1.0, "high", "kharif", [], [], land)):
                reason = r["components"]["slope"]["reason"]
                assert f"why.{reason['key']}" in ui, reason
                assert f"landname.{land}" in ui and f"land.{land}" in ui


# ------------------------------------------------------------------------------------------ simple flow, voice, speech
_CLIM = Climatology((22, 24, 27, 28.5, 27.5, 25, 24, 24, 24.5, 24, 22.5, 21.5), (60,) * 12, (3, 5, 10, 45, 110, 80, 110, 140, 190, 160, 60, 15))   # synthetic
_SV = season_values(_CLIM, "kharif")
WEATHER = {"values": {k: _SV[k] for k in ("temperature", "humidity", "rainfall")}, "clim": _CLIM, "source": "t", "approximate": False, "annual_rain_mm": _SV["annual_rain_mm"]}


@pytest.fixture(scope="module")
def rset():
    return RecommenderSet.load()


def test_simple_flow_carries_slope_information(rset):
    flat = build_simple_result(WEATHER, {}, "kharif", "high", 1.0, "maize", rset)
    steep = build_simple_result(WEATHER, {}, "kharif", "high", 1.0, "maize", rset, land_slope="steep")
    assert flat["land_slope"] == "flat" and steep["land_slope"] == "steep"
    assert all(i["slope"]["bucket"] == "flat" for i in flat["items"])
    assert steep["asked"]["slope"]["bucket"] == "poor"
    assert all(i["slope"]["bucket"] in ("fine", "care", "poor") for i in steep["items"])


@pytest.mark.parametrize("text,land", [("steep hill with terraces", "steep_terraced"), ("gentle slope", "gentle"), ("flat land", "flat"), ("hilly land", "steep"),
                                       ("ಮೆಟ್ಟಿಲು ಬೇಸಾಯ", "steep_terraced"), ("ಸ್ವಲ್ಪ ಇಳಿಜಾರು", "gentle"), ("ಗುಡ್ಡದ ಭೂಮಿ", "steep"), ("ಸಮತಟ್ಟಾದ ಭೂಮಿ", "flat"),
                                       ("सीढ़ीदार खेती", "steep_terraced"), ("हल्की ढलान", "gentle"), ("पहाड़ी ज़मीन", "steep"), ("समतल ज़मीन", "flat")])
def test_spoken_land_types(text, land):
    assert parse_answers(text).slope == land


def test_the_normal_example_sentence_has_no_slope_in_it():
    for lang in ("en", "kn", "hi"):
        assert parse_answers(ui_strings(lang)["v.example"]).slope is None


def test_spoken_longer_sentence_sets_several_things_at_once():
    it = parse_answers("kharif rain only steep hill with terraces two acres coffee show crops")
    assert (it.season, it.water, it.slope, it.crop, it.area, it.go) == ("kharif", "low", "steep_terraced", "coffee", 2.0, True)


def test_read_aloud_script_mentions_the_slope_only_on_sloping_land(rset):
    from src.i18n import t
    from src.ui_simple import month_text
    T = lambda k, **kw: t(k, "en", **kw)
    args = (T, lambda c: T(f"crop.{c}"), lambda m: month_text(T, m))
    assert "slope" not in build_speech(build_simple_result(WEATHER, {}, "kharif", "high", 1.0, None, rset), *args).lower()
    steep = build_speech(build_simple_result(WEATHER, {}, "kharif", "high", 1.0, None, rset, land_slope="steep"), *args)
    assert re.search(r"(Suits your land|Needs care on a slope|Not advised on this slope)", steep)


# ------------------------------------------------------------------------------------------ both screens
def _simple(lang="en", slope="steep", crop="maize"):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["s_loc"] = Location(13.34, 77.10, "Tumakuru, Karnataka, India", "geocoded")
    at.session_state["s_weather_override"] = WEATHER
    at.run()
    if lang != "en":
        at.sidebar.radio(key="lang_sel").set_value(lang).run()
    at.radio(key="s_season").set_value("kharif"); at.radio(key="s_water").set_value("high"); at.radio(key="s_slope").set_value(slope)
    if crop:
        at.selectbox(key="s_my_crop").set_value(crop)
    at.run()
    [b for b in at.button if b.key == "s_go"][0].click().run()
    return at


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_simple_screen_shows_slope_tags_and_the_terrace_guide(lang):
    at = _simple(lang, "steep")
    assert not at.exception
    ui = ui_strings(lang)
    cards = " ".join(m.value for m in at.markdown if 'class="card' in m.value)
    assert any(ui[f"s.slope_tag.{b}"] in cards for b in ("fine", "care", "poor"))
    guide = [e for e in at.expander if e.label == ui["t.title"]]
    assert len(guide) == 1 and guide[0].proto.expanded is True                       # opened automatically for sloping land
    body = " ".join(m.value for m in at.markdown)
    assert ui["t.principles"] in body and ui["landname.steep"] in body
    assert ui["s.slope_q"] in " ".join(r.label for r in at.radio)


def test_flat_land_shows_no_slope_tags_but_keeps_the_guide_closed():
    at = _simple("en", "flat")
    cards = " ".join(m.value for m in at.markdown if 'class="card' in m.value)
    assert "Suits your land" not in cards and "Needs care on a slope" not in cards and "Not advised on this slope" not in cards
    guide = [e for e in at.expander if e.label == ui_strings("en")["t.title"]]
    assert len(guide) == 1 and guide[0].proto.expanded is False


def test_the_guide_adapts_the_crop_advice_to_the_crops_shown():
    at = _simple("en", "steep_terraced", crop="coffee")
    body = " ".join(m.value for m in at.markdown)
    assert "Tree and plantation crops" in body and "Coffee" in body


def test_saying_the_land_type_changes_the_form():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.session_state["_test_voice_inject"] = {"v_answers": {"id": 1, "text": "steep hill with terraces", "lang": "x"}}
    at.run()
    assert at.session_state["s_slope"] == "steep_terraced" and not at.exception
    assert any("a steep hill with terraces" in s.value for s in at.success)


def test_detailed_screen_has_the_slope_input_the_tab_and_the_slope_row():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio(key="ui_mode").set_value("detailed").run()
    at.sidebar.radio(key="loc_method").set_value("latlon").run()
    at.sidebar.number_input(key="lat_in").set_value(12.97); at.sidebar.number_input(key="lon_in").set_value(77.59)
    at.sidebar.button(key="btn_coords").click().run()
    at.sidebar.selectbox(key="land_slope_in").set_value("steep").run()
    at.number_input(key="temperature").set_value(24.0); at.number_input(key="humidity").set_value(70.0); at.number_input(key="rainfall").set_value(120.0)
    for k, v in (("n_in", 80), ("p_in", 40), ("k_in", 40)):
        at.sidebar.number_input(key=k).set_value(v)
    at.sidebar.number_input(key="ph_input").set_value(6.4); at.run()
    [b for b in at.button if "🌱" in b.label][0].click().run()
    assert not at.exception
    assert any("Terrace farming" in t.label for t in at.tabs)
    assert any("Slope / terraces" in str(df.value) for df in at.dataframe)         # the slope component appears in the score breakdown
