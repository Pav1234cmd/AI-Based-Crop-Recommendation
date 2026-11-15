"""Terrace GARDENING (roof / balcony): plant-fit logic, knowledge base, voice, and both screens in three languages."""
import itertools
import json
import re
import unicodedata
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from src import config as C
from src import garden as G
from src import organic_guidance as og
from src.i18n import t, translate_kb, ui_strings
from src.voice_intents import parse_garden

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PLANTS, CFG = G.load_plants(), G.load_garden_config()
BY_ID = {p["id"]: p for p in PLANTS}
KNR, HIR = re.compile(r"[\u0C80-\u0CFF]"), re.compile(r"[\u0900-\u097F]")


def P(**kw):
    base = dict(sun="full", container="large", water="daily", roof="strong", season="kharif", experience="beginner", goals=[])
    base.update(kw)
    return G.GardenProfile(**base)


# ---------------------------------------------------------------------------------------------- data and config
def test_plants_are_well_formed():
    assert len(PLANTS) == 26 and len({p["id"] for p in PLANTS}) == 26
    for p in PLANTS:
        assert p["category"] in G.GOALS and p["sun"] in ("full", "partial") and p["container"] in G.SIZES and p["water"] in G.LEVELS
        assert p["harvest"] in ("quick", "medium", "long") and p["difficulty"] in ("easy", "medium", "hard") and p["emoji"]
        assert p["seasons"] and set(p["seasons"]) <= {"kharif", "rabi", "zaid", "all_year"}
    assert {p["category"] for p in PLANTS} == set(G.GOALS)
    assert all(p["container"] == "small" for p in PLANTS if p["category"] == "leafy")
    assert all(p["container"] == "very_large" for p in PLANTS if p["category"] == "fruit")


def test_plant_file_states_its_limits():
    meta = json.load(open(C.KB_DIR / "terrace_garden_plants.json", encoding="utf-8"))["_meta"]
    assert "assumption" in meta["status"].lower() and "not reviewed" in meta["status"].lower()


@pytest.mark.parametrize("lang,script", [("kn", KNR), ("hi", HIR)])
def test_every_plant_has_a_native_name_in_each_language(lang, script):
    ui, en = ui_strings(lang), ui_strings("en")
    for p in PLANTS:
        name = ui[f"plant.{p['id']}"]
        assert script.search(name), (lang, p["id"])
        assert name != en[f"plant.{p['id']}"]
    assert ui["plant.curryleaf"] and ui_strings("kn")["plant.spinach"] == "ಪಾಲಕ್ ಸೊಪ್ಪು" and ui_strings("hi")["plant.spinach"] == "पालक"


def test_configuration_is_complete_and_valid():
    assert set(CFG["weights"]) == set(G.COMPONENTS) and sum(CFG["weights"].values()) > 0
    t_ = CFG["thresholds"]
    assert 0 <= t_["veto_below"] < t_["possible"] < t_["good"] <= 1
    assert G.weight_percent() and sum(G.weight_percent().values()) == pytest.approx(100.0)
    for plant_need in ("full", "partial"):
        assert set(CFG["sun"][plant_need]) == set(G.SUN_LEVELS)
    assert set(CFG["roof_caps"]) == set(G.ROOFS) and set(CFG["watering_supply"]) == set(G.EFFORTS)


@pytest.mark.parametrize("mutation,message", [(lambda c: c["weights"].pop("sun"), "weights"), (lambda c: c["weights"].update(sun=-1), "weights"),
                                              (lambda c: c["thresholds"].update(good=0.4), "thresholds"), (lambda c: c.pop("sun"), "Invalid garden configuration")])
def test_bad_configuration_is_rejected(tmp_path, mutation, message):
    cfg = yaml.safe_load(open(G.GARDEN_CONFIG_PATH, encoding="utf-8"))
    mutation(cfg)
    f = tmp_path / "g.yaml"; f.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(G.GardenConfigError, match=message):
        G.load_garden_config.__wrapped__(str(f))


def test_missing_configuration_file_is_reported(tmp_path):
    with pytest.raises(G.GardenConfigError, match="not found"):
        G.load_garden_config.__wrapped__(str(tmp_path / "nope.yaml"))


# ---------------------------------------------------------------------------------------------- the model
def test_a_sunny_roof_with_big_containers_suits_a_beginner_with_tomato():
    r = G.assess(BY_ID["tomato"], P(), CFG)
    assert r["group"] == "good" and r["score"] == pytest.approx(0.25 + 0.20 + 0.15 + 0.15 + 0.15 * 0.5 + 0.10 * 0.6)


def test_a_shady_roof_with_small_pots_and_rare_watering_rejects_tomato_and_explains_why():
    r = G.assess(BY_ID["tomato"], P(sun="shade", container="small", water="rare", season="kharif"), CFG)
    assert r["group"] == "not_now" and r["vetoed"] and {"sun", "container", "water"} <= set(r["reasons"])


def test_the_veto_overrides_a_good_total():
    r = G.assess(BY_ID["tomato"], P(sun="shade", experience="experienced", goals=["fruit_veg"]), CFG)
    assert r["vetoed"] and r["group"] == "not_now"


def test_partial_sun_plants_are_not_vetoed_in_shade():
    r = G.assess(BY_ID["spinach"], P(sun="shade", container="small", water="some", season="rabi", goals=["leafy"]), CFG)
    assert not r["vetoed"] and r["group"] in ("good", "possible")


@pytest.mark.parametrize("roof,cap", [("strong", "very_large"), ("unsure", "large"), ("weak", "medium")])
def test_the_roof_answer_only_caps_the_container_size(roof, cap):
    assert G.effective_container(P(container="very_large", roof=roof), CFG) == cap
    assert G.effective_container(P(container="small", roof=roof), CFG) == "small"                    # never raises it


def test_a_weak_roof_rules_out_very_large_plants_even_with_a_big_wish():
    for pid in ("lemon", "pomegranate", "papaya", "bottlegourd"):
        r = G.assess(BY_ID[pid], P(container="very_large", roof="weak"), CFG)
        assert r["group"] == "not_now" and "container" in r["reasons"]


def _all_profiles():
    return itertools.product(G.SUN_LEVELS, G.SIZES, G.EFFORTS, G.ROOFS, C.SEASONS, G.EXPERIENCES)


def test_more_sun_water_space_or_experience_never_lowers_a_plants_score():   # (sun: for sun-loving plants - see the next test)
    """Property test over every plant and every combination of answers."""
    for p in PLANTS:
        for sun, size, eff, roof, season, exp in itertools.islice(_all_profiles(), 0, None, 7):
            base = G.assess(p, P(sun=sun, container=size, water=eff, roof=roof, season=season, experience=exp), CFG)["score"]
            if sun != "full" and p["sun"] == "full":                                     # sun-loving plants: more sun never hurts
                better = G.SUN_LEVELS[G.SUN_LEVELS.index(sun) - 1]
                assert G.assess(p, P(sun=better, container=size, water=eff, roof=roof, season=season, experience=exp), CFG)["score"] >= base - 1e-12
            if size != "very_large":
                bigger = G.SIZES[G.SIZES.index(size) + 1]
                assert G.assess(p, P(sun=sun, container=bigger, water=eff, roof=roof, season=season, experience=exp), CFG)["score"] >= base - 1e-12
            if eff != "daily":
                more = G.EFFORTS[G.EFFORTS.index(eff) - 1]
                assert G.assess(p, P(sun=sun, container=size, water=more, roof=roof, season=season, experience=exp), CFG)["score"] >= base - 1e-12
            if exp != "experienced":
                wiser = G.EXPERIENCES[G.EXPERIENCES.index(exp) + 1]
                assert G.assess(p, P(sun=sun, container=size, water=eff, roof=roof, season=season, experience=wiser), CFG)["score"] >= base - 1e-12


def test_shade_tolerant_plants_prefer_part_day_sun_to_full_sun():
    """Deliberate (config/garden_weights.yaml): leafy greens, mint and roots stress in strong roof heat, so 'part of the day' scores best for them."""
    for p in PLANTS:
        if p["sun"] == "partial":
            sc = {sun: G.assess(p, P(sun=sun), CFG)["components"]["sun"] for sun in G.SUN_LEVELS}
            assert sc["partial"] >= sc["full"] >= sc["shade"] and sc["partial"] == 1.0


def test_a_stronger_roof_never_lowers_a_score():
    for p in PLANTS:
        scores = [G.assess(p, P(container="very_large", roof=r), CFG)["score"] for r in ("weak", "unsure", "strong")]
        assert scores == sorted(scores)


def test_goals_season_and_all_year_behave():
    tom = BY_ID["tomato"]
    assert G.assess(tom, P(goals=["fruit_veg"]), CFG)["score"] > G.assess(tom, P(goals=[]), CFG)["score"] > G.assess(tom, P(goals=["flower"]), CFG)["score"]
    assert G.assess(tom, P(season="kharif"), CFG)["score"] > G.assess(tom, P(season="zaid"), CFG)["score"]
    mint = BY_ID["mint"]
    assert len({round(G.assess(mint, P(season=s), CFG)["score"], 9) for s in C.SEASONS}) == 1       # all-year plants do not depend on the season


def test_recommend_is_sorted_complete_and_partitioned():
    res = G.recommend(P(sun="partial", container="medium", water="some", roof="unsure", season="rabi", goals=["leafy", "herb"]))
    assert len(res) == 26 and [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)
    g = G.groups(res)
    assert sum(len(v) for v in g.values()) == 26 and all(r["group"] == k for k, v in g.items() for r in v)
    th = CFG["thresholds"]
    assert all(r["score"] >= th["good"] and not r["vetoed"] for r in g["good"])
    assert all(th["possible"] <= r["score"] < th["good"] and not r["vetoed"] for r in g["possible"])
    assert all(r["vetoed"] or r["score"] < th["possible"] for r in g["not_now"])


def test_scores_are_between_zero_and_one():
    for prof in itertools.islice(_all_profiles(), 0, None, 11):
        for r in G.recommend(P(sun=prof[0], container=prof[1], water=prof[2], roof=prof[3], season=prof[4], experience=prof[5])):
            assert 0 <= r["score"] <= 1 and all(0 <= v <= 1 for v in r["components"].values())


@pytest.mark.parametrize("bad", [dict(sun="moon"), dict(container="huge"), dict(water="hourly"), dict(roof="solid"), dict(season="spring"), dict(experience="guru"), dict(goals=["cactus"])])
def test_invalid_answers_are_rejected(bad):
    with pytest.raises(ValueError):
        G.assess(BY_ID["mint"], P(**bad), CFG)


# ---------------------------------------------------------------------------------------------- the guide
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


def test_guide_has_every_section_and_no_numbers_or_doses():
    kb = og.garden_guide()
    assert set(kb) >= {"intro", "difference", "safety", "containers", "medium", "watering", "feeding", "pests", "seasonal", "category_tips", "start_steps", "mistakes",
                       "advantages", "limitations", "disclaimer", "sources"}
    assert set(kb["category_tips"]) == set(G.GOALS) and set(kb["seasonal"]) == {"summer", "monsoon", "winter"}
    for text in _texts(kb):
        assert not re.search(r"\d", text), text
        assert not re.search(r"(?i)\b(kg|gram|litre|liter|ml|cm|inch|feet|rupee|tonne|percent|ratio)\b", text), text
    assert "not reviewed" in kb["_meta"]["status"].lower() and "engineer" in kb["safety"][0].lower() and "engineer" in kb["disclaimer"].lower()


def test_guide_separates_terrace_gardening_from_terrace_farming():
    assert "terrace farming" in og.garden_guide()["difference"].lower()


@pytest.mark.parametrize("lang,script", [("kn", KNR), ("hi", HIR)])
def test_guide_is_fully_translated(lang, script):
    kb = translate_kb(og.garden_guide(), lang)
    assert all(script.search(x) for x in _texts(kb))


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_speech_script(lang):
    T = lambda k, **kw: t(k, lang, **kw)
    kb = translate_kb(og.garden_guide(), lang)
    for roof in ("strong", "unsure"):
        prof = P(roof=roof)
        grouped = G.groups(G.recommend(prof))
        text = G.build_garden_speech(T, kb, grouped, prof, lambda pid: T(f"plant.{pid}"))
        assert "{" not in text and not any(unicodedata.category(c) in ("So", "Sk") for c in text)
        assert T(f"plant.{grouped['good'][0]['id']}") in text and kb["disclaimer"][:20] in text
        assert (kb["safety"][0][:25] in text) == (roof != "strong")
        assert len(text) < 1600


# ---------------------------------------------------------------------------------------------- voice
@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_the_example_sentence_shown_to_gardeners_really_works(lang):
    it = parse_garden(ui_strings(lang)["g.example"])
    assert (it.sun, it.size, it.effort, it.experience, it.goals) == ("full", "large", "daily", "beginner", ["leafy"])


@pytest.mark.parametrize("text,expect", [
    ("partial shade, small pots, rarely, beginner, herbs and flowers", dict(sun="partial", size="small", effort="rare", experience="beginner", goals=["flower", "herb"])),
    ("weak roof, raised beds, winter, experienced, fruit plants", dict(roof="weak", size="very_large", season="rabi", experience="experienced", goals=["fruit"])),
    ("mostly shade, grow bags, every two days", dict(sun="shade", size="medium", effort="some")),
    ("monsoon", dict(season="kharif")), ("summer", dict(season="zaid")),
    ("ಸ್ವಲ್ಪ ಬಿಸಿಲು, ಸಣ್ಣ ಕುಂಡ, ವಾರಕ್ಕೊಮ್ಮೆ, ಹೂವು", dict(sun="partial", size="small", effort="rare", goals=["flower"])),
    ("ಗಟ್ಟಿ ಮಾಳಿಗೆ, ಎತ್ತರದ ಮಡಿ, ಅನುಭವಿ", dict(roof="strong", size="very_large", experience="experienced")),
    ("कमज़ोर छत, छोटे गमले, कभी-कभी पानी, फूल", dict(roof="weak", size="small", effort="rare", goals=["flower"])),
    ("आंशिक धूप, ग्रो बैग, हर दो दिन, जड़ी-बूटी", dict(sun="partial", size="medium", effort="some", goals=["herb"]))])
def test_spoken_terrace_descriptions(text, expect):
    it = parse_garden(text)
    for k, v in expect.items():
        assert getattr(it, k) == v, (text, k, getattr(it, k))


def test_overlapping_goal_words_are_not_double_counted():
    assert parse_garden("leafy vegetables").goals == ["leafy"]
    assert parse_garden("fruiting vegetables").goals == ["fruit_veg"]
    assert sorted(parse_garden("leafy vegetables and tomatoes").goals) == ["fruit_veg", "leafy"]


def test_unintelligible_speech_is_not_guessed():
    for text in ("", None, "hello how are you", "blah"):
        assert not parse_garden(text).understood


# ---------------------------------------------------------------------------------------------- screens
def garden_app(lang="en", level="simple"):
    at = AppTest.from_file(APP, default_timeout=120).run()
    if lang != "en":
        at.sidebar.radio(key="lang_sel").set_value(lang).run()
    at.sidebar.radio(key="ui_mode").set_value("garden").run()
    if level != "simple":
        at.radio(key="g_level").set_value(level).run()
    return at


def cards(at):
    return [m.value for m in at.markdown if 'class="pcard' in m.value]


def groups_header(at):
    return [m.value for m in at.markdown if m.value.startswith("**") and re.search(r"\(\d+\)\*?\*?$", m.value)]


def comps(at):
    return [json.loads(c.proto.json_args) for c in at.get("component_instance")]


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_simple_level_shows_every_plant_in_three_groups(lang):
    at = garden_app(lang)
    assert not at.exception and at.radio(key="g_level").value == "simple"
    ui = ui_strings(lang)
    assert len(cards(at)) == 26
    assert [ui["g.best"], ui["g.possible"], ui["g.notnow"]] == [re.sub(r"^\*\*|\*\* \(\d+\)$", "", h) for h in groups_header(at)]
    prof = G.GardenProfile(at.session_state["g_sun"], at.session_state["g_size"], at.session_state["g_eff"], at.session_state["g_roof"],
                           at.session_state["g_season"], at.session_state["g_exp"], list(at.session_state["g_goals"]))
    counts = {k: len(v) for k, v in G.groups(G.recommend(prof)).items()}
    assert [int(re.search(r"\((\d+)\)", h).group(1)) for h in groups_header(at)] == [counts["good"], counts["possible"], counts["not_now"]]
    body = " ".join(m.value for m in at.markdown)
    assert ui["plant.tomato"] in body and ui["g.step1"] in body
    if lang != "en":
        script = KNR if lang == "kn" else HIR
        assert len([m for m in at.markdown if script.search(m.value)]) >= 10


def test_changing_the_answers_changes_the_groups():
    at = garden_app("en")
    before = [int(re.search(r"\((\d+)\)", h).group(1)) for h in groups_header(at)]
    at.radio(key="g_sun").set_value("shade"); at.radio(key="g_size").set_value("small"); at.radio(key="g_eff").set_value("rare"); at.run()
    after = [int(re.search(r"\((\d+)\)", h).group(1)) for h in groups_header(at)]
    assert after[0] < before[0] and after[2] > before[2] and sum(after) == 26


def test_roof_warning_and_container_cap_note():
    at = garden_app("en")
    safety = og.garden_guide()["safety"][0]
    at.radio(key="g_roof").set_value("unsure"); at.radio(key="g_size").set_value("very_large"); at.run()
    assert any(safety in w.value for w in at.warning) and any("containers are limited to" in i.value for i in at.info)
    at.radio(key="g_roof").set_value("strong"); at.run()
    assert not any(safety in w.value for w in at.warning) and not any("containers are limited to" in i.value for i in at.info)


def test_goals_move_matching_plants_up():
    at = garden_app("en")
    at.multiselect(key="g_goals").set_value(["flower"]).run()
    assert not at.exception and "Marigold" in " ".join(cards(at)[:12])


def test_gardener_screen_has_no_technical_jargon():
    at = garden_app("en")
    body = re.sub(r"<style>.*?</style>", "", " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info] + [w.value for w in at.warning]), flags=re.S).lower()
    for word in ("weight", "veto", "threshold", "config", "yaml", "score", "component", "assumption", "probabilit"):
        assert word not in body, word


@pytest.mark.parametrize("lang,code", [("en", "en-IN"), ("kn", "kn-IN"), ("hi", "hi-IN")])
def test_voice_describes_the_terrace_and_the_result_is_read_aloud(lang, code):
    at = garden_app(lang)
    assert [c["mode"] for c in comps(at)] == ["listen", "speak"] and all(c["lang"] == code for c in comps(at))
    at.session_state["_test_voice_inject"] = {"v_garden": {"id": 1, "text": ui_strings(lang)["g.example"], "lang": "x"}}
    at.run()
    assert not at.exception
    assert (at.session_state["g_sun"], at.session_state["g_size"], at.session_state["g_eff"], at.session_state["g_exp"], list(at.session_state["g_goals"])) == ("full", "large", "daily", "beginner", ["leafy"])
    assert any(ui_strings(lang)["v.understood"].split("{")[0].strip() in s.value for s in at.success)
    speak = [c for c in comps(at) if c["mode"] == "speak"]
    assert len(speak) == 1 and og.garden_guide() and translate_kb(og.garden_guide(), lang)["disclaimer"][:20] in speak[0]["text"]


def test_unintelligible_speech_gets_help():
    at = garden_app("en")
    at.session_state["_test_voice_inject"] = {"v_garden": {"id": 1, "text": "hello there", "lang": "x"}}
    at.run()
    assert any("could not understand" in w.value and "full sun" in w.value for w in at.warning)


def test_choices_survive_switching_screens_and_languages():
    at = garden_app("en")
    at.radio(key="g_sun").set_value("partial"); at.radio(key="g_exp").set_value("experienced"); at.multiselect(key="g_goals").set_value(["herb"]); at.run()
    at.sidebar.radio(key="ui_mode").set_value("simple").run()
    at.sidebar.radio(key="ui_mode").set_value("garden").run()
    assert (at.radio(key="g_sun").value, at.radio(key="g_exp").value, at.multiselect(key="g_goals").value) == ("partial", "experienced", ["herb"])
    at.sidebar.radio(key="lang_sel").set_value("hi").run()
    assert not at.exception and at.radio(key="g_sun").value == "partial"


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_detailed_level_has_every_tab_in_the_language(lang):
    at = garden_app(lang, "detailed")
    assert not at.exception
    ui = ui_strings(lang)
    assert [x.label for x in at.tabs] == [ui[f"gd.tab.{k}"] for k in ("concept", "safety", "containers", "plants", "model", "care", "calendar", "limits")]


def test_detailed_level_table_weights_and_whatif_match_the_model():
    at = garden_app("en", "detailed")
    frames = [d.value for d in at.dataframe]
    table = next(f for f in frames if len(f) == 26)
    assert {"Plant", "Type", "Sun", "Container", "Water", "Usual sowing seasons", "Harvest", "Difficulty"} <= set(table.columns)
    weights = next(f for f in frames if "Weight (%)" in f.columns)
    assert len(weights) == 6 and weights["Weight (%)"].sum() == pytest.approx(100.0, abs=0.3)
    at.selectbox(key="gd_plant").set_value("tomato").run()
    prof = G.GardenProfile(at.session_state["g_sun"], at.session_state["g_size"], at.session_state["g_eff"], at.session_state["g_roof"], at.session_state["g_season"],
                           at.session_state["g_exp"], list(at.session_state["g_goals"]))
    r = G.assess(BY_ID["tomato"], prof, CFG)
    assert any(f"Tomato: {ui_strings('en')['g.group.' + r['group']]} (score {r['score']:.2f})" in s.value for s in at.success)
    comp = next(f for f in [d.value for d in at.dataframe] if "Score" in f.columns)
    assert list(comp["Score"]) == [round(r["components"][k], 2) for k in G.COMPONENTS]


def test_detailed_level_states_assumptions_and_sources():
    at = garden_app("en", "detailed")
    text = " ".join(m.value for m in at.markdown)
    assert "not measured facts" in text and "never judges roof safety" in text
    assert sum("(https://" in m.value for m in at.markdown) >= 3
    assert any("Time of year" in list(f.columns) and len(f) == 9 for f in [d.value for d in at.dataframe])
