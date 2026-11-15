import json
import re

import pytest

from src import config as C
from src.i18n import ui_strings
from src.voice_intents import (CROPS, clean_place, find_place, normalize, parse_answers, parse_land, voice_place_search, _gazetteer)


@pytest.mark.parametrize("text,season", [("kharif", "kharif"), ("Rabi season please", "rabi"), ("in summer", "zaid"), ("ಖಾರಿಫ್", "kharif"), ("ಮುಂಗಾರು ಬೆಳೆ", "kharif"),
                                         ("ರಬಿ", "rabi"), ("ಬೇಸಿಗೆ", "zaid"), ("खरीफ", "kharif"), ("रबी की फसल", "rabi"), ("गर्मी", "zaid")])
def test_seasons(text, season):
    assert parse_answers(text).season == season


@pytest.mark.parametrize("text,water", [("rain only", "low"), ("only rain no irrigation", "low"), ("some irrigation", "medium"), ("water from a well", "medium"), ("plenty of water", "high"),
                                        ("ಮಳೆ ಮಾತ್ರ", "low"), ("ಸ್ವಲ್ಪ ನೀರಾವರಿ", "medium"), ("ಸಾಕಷ್ಟು ನೀರು", "high"),
                                        ("सिर्फ बारिश", "low"), ("केवल बारिश", "low"), ("कुछ सिंचाई", "medium"), ("भरपूर पानी", "high")])
def test_water(text, water):
    assert parse_answers(text).water == water


@pytest.mark.parametrize("text,expected", [
    ("two acres", (2, "acre")), ("2.5 hectares", (2.5, "hectare")), ("one and a half acres", (1.5, "acre")), ("twenty five acres", (25, "acre")), ("10 acre", (10, "acre")),
    ("half acre", (0.5, "acre")), ("डेढ़ एकड़", (1.5, "acre")), ("ढाई एकड़", (2.5, "acre")), ("साढ़े तीन एकड़", (3.5, "acre")), ("दो हेक्टेयर", (2, "hectare")),
    ("ಒಂದೂವರೆ ಎಕರೆ", (1.5, "acre")), ("ಎರಡು ಎಕರೆ", (2, "acre")), ("ಐದು ಎಕರೆ", (5, "acre")), ("२ एकड़", (2, "acre")), ("೩ ಎಕರೆ", (3, "acre")),
])
def test_land_sizes(text, expected):
    assert parse_land(text) == expected


@pytest.mark.parametrize("text", ["two", "acres", "5000 acres", "0 acres", "hello world", ""])
def test_land_needs_a_sensible_number_next_to_a_unit(text):
    assert parse_land(text) is None


def test_every_crop_is_understood_in_every_language_using_the_apps_own_crop_names():
    """The names shown on screen must also be understood when spoken (guards drift between UI names and voice vocabulary)."""
    for lang in ("en", "kn", "hi"):
        names = ui_strings(lang)
        for crop in json.load(open(C.METADATA_PATH))["classes"]:
            shown = names[f"crop.{crop}"]
            for variant in [shown] + re.findall(r"[^()]+", shown):
                variant = variant.strip()
                if variant:
                    assert parse_answers(variant).crop == crop, (lang, crop, variant)


def test_all_crops_have_vocabulary_in_each_script():
    for crop, words in CROPS.items():
        assert any(re.fullmatch(r"[a-z ]+", w) for w in words), crop
        assert any(re.search(r"[\u0C80-\u0CFF]", w) for w in words), crop
        assert any(re.search(r"[\u0900-\u097F]", w) for w in words), crop


@pytest.mark.parametrize("text,crop", [("water melon", "watermelon"), ("melon", "muskmelon"), ("paddy", "rice"), ("corn", "maize"), ("urad dal", "blackgram"),
                                       ("ಮಾವಿನ ತೋಟ", "mango"), ("ತೆಂಗಿನ ಮರ", "coconut"), ("ಭತ್ತವನ್ನು", "rice"), ("आम की खेती", "mango"), ("कपास", "cotton")])
def test_crop_synonyms_and_word_endings(text, crop):
    assert parse_answers(text).crop == crop


def test_ambiguous_words_are_not_misread_as_crops():
    assert parse_answers("ಹೆಸರು").crop is None              # 'hesaru' also means 'name' in Kannada: only 'hesaru kaalu' is mung bean
    assert parse_answers("average income").crop is None        # 'आम'/'mango' must be whole words
    assert parse_answers("आमदनी").crop is None


@pytest.mark.parametrize("text,go", [("show me the best crops", True), ("recommend", True), ("ಬೆಳೆಗಳನ್ನು ತೋರಿಸಿ", True), ("दिखाओ", True), ("फसलें बताइए", True), ("rice", False)])
def test_show_crops_command(text, go):
    assert parse_answers(text).go is go


def test_confirm_only_when_nothing_else_is_said():
    assert parse_answers("yes").confirm and parse_answers("ಹೌದು").confirm and parse_answers("हाँ ठीक है").confirm
    assert not parse_answers("yes rice").confirm


@pytest.mark.parametrize("text,lang", [("kannada", "kn"), ("ಕನ್ನಡ", "kn"), ("hindi", "hi"), ("हिंदी", "hi"), ("english", "en"), ("change to Kannada", "kn")])
def test_language_commands(text, lang):
    assert parse_answers(text).language == lang


def test_a_long_sentence_mentioning_kannada_is_not_a_language_command():
    assert parse_answers("my farm is in dakshina kannada district near the river").language is None


def test_unintelligible_speech_is_reported_not_guessed():
    for t in ("", None, "hello how are you today", "ಅಂ ಅಃ", "blah blah"):
        assert not parse_answers(t).understood


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_the_example_sentence_shown_to_farmers_really_works(lang):
    it = parse_answers(ui_strings(lang)["v.example"])
    assert {slot for slot, _ in it.items} == {"season", "water", "land", "crop", "go"}, (lang, it.items)


def test_normalize_handles_digits_punctuation_and_zero_width_characters():
    assert normalize("Two,  ACRES!!") == "two acres"
    assert normalize("೧೨ ಎಕರೆ") == "12 ಎಕರೆ" and normalize("२.५ एकड़") == "2.5 एकड़"
    assert normalize("a\u200bb") == "ab" and normalize(None) == ""


# ------------------------------------------------------------------------------------------- places
@pytest.mark.parametrize("said,clean", [("My farm is in Tumakuru please", "tumakuru"), ("I am from Mysore", "mysore"), ("in Hassan", "hassan"),
                                        ("ನನ್ನ ಹೊಲ ತುಮಕೂರು ಹತ್ತಿರ", "ತುಮಕೂರು"), ("मेरा खेत तुमकुरु में है", "तुमकुरु"), ("Tumakuru, Karnataka", "tumakuru karnataka")])
def test_clean_place(said, clean):
    assert clean_place(said) == clean


def test_gazetteer_data_is_sane():
    places = _gazetteer()
    assert len(places) >= 45
    names = [p["en"][0] for p in places]
    assert len(names) == len(set(names))
    for p in places:
        assert 6.5 <= p["lat"] <= 37.5 and 68 <= p["lon"] <= 97.5, p["en"]
        assert p["en"] and p["kn"] and p["hi"] and p["state"]
        assert all(re.search(r"[\u0C80-\u0CFF]", a) for a in p["kn"]) and all(re.search(r"[\u0900-\u097F]", a) for a in p["hi"])
    assert "approximate" in json.load(open(C.KB_DIR / "places_in.json"))["_meta"]["label"].lower()


def test_every_alias_finds_its_own_place():
    for p in _gazetteer():
        for alias in p["en"] + p["kn"] + p["hi"]:
            assert find_place(alias)["en"][0] == p["en"][0], alias
            assert find_place(f"my farm is near {alias}")["en"][0] == p["en"][0] if alias.isascii() else True


@pytest.mark.parametrize("said,found", [("ತುಮಕೂರಿನಲ್ಲಿ", "Tumakuru"), ("मेरा खेत तुमकुरु में है", "Tumakuru"), ("Mysore", "Mysuru"), ("ಹುಬ್ಬಳ್ಳಿ ಹತ್ತಿರ", "Hubballi"), ("Tumakuru Karnataka", "Tumakuru")])
def test_offline_place_matching_handles_scripts_and_word_endings(said, found):
    assert find_place(said)["en"][0] == found


def test_unknown_place_is_not_guessed():
    assert find_place("some unknown village xyz") is None and find_place("") is None


def _fake_geocoder(calls):
    from src.location_service import Location, LocationNotFoundError

    def fake(q):
        calls.append(q)
        if q.lower() == "kunigal":
            return [Location(13.02, 77.03, "Kunigal, Tumakuru, Karnataka, India", "geocoded")]
        raise LocationNotFoundError("no")
    return fake


def test_exact_offline_place_never_calls_the_online_service():
    calls = []
    cands, how = voice_place_search("my farm is in Tumakuru district", _fake_geocoder(calls))
    assert how == "offline" and calls == [] and cands[0].latitude == pytest.approx(13.3379)


def test_unknown_village_goes_online():
    calls = []
    cands, how = voice_place_search("in Kunigal", _fake_geocoder(calls))
    assert how == "online" and cands[0].label.startswith("Kunigal")


def test_village_inside_a_known_district_is_not_replaced_by_the_district():
    """'Kunigal Tumakuru' must find the village, not silently return Tumakuru town (the old behaviour)."""
    calls = []
    cands, how = voice_place_search("Kunigal Tumakuru", _fake_geocoder(calls))
    assert how == "online" and cands[0].label.startswith("Kunigal") and calls == ["kunigal tumakuru", "kunigal, tumakuru", "kunigal"]


def test_offline_match_is_the_safety_net_when_the_online_service_fails():
    from src.location_service import GeocodingError

    def down(q):
        raise GeocodingError("service down")
    cands, how = voice_place_search("Kunigal Tumakuru", down)
    assert how == "offline" and cands[0].label.startswith("Tumakuru")        # the label tells the farmer which place was used


def test_nothing_found_is_reported():
    calls = []
    assert voice_place_search("zzzz qqqq", _fake_geocoder(calls))[1] == "none" and voice_place_search("zzzz", None)[1] == "none"


@pytest.mark.parametrize("said,exact", [("tumakuru", True), ("Tumakuru district", True), ("Tumakuru Karnataka", True), ("ತುಮಕೂರಿನಲ್ಲಿ", True),
                                        ("kunigal tumakuru", False), ("hebbur tumakuru", False)])
def test_is_exact(said, exact):
    from src.voice_intents import _is_exact
    assert _is_exact(clean_place(said), find_place(said)) is exact
