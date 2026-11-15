"""Translation quality guards: real meanings instead of English words in Kannada/Hindi letters."""
import json
import re
import unicodedata

import pytest

from src import config as C
from src.i18n import ui_strings

KNR, HIR = re.compile(r"[\u0C80-\u0CFF]"), re.compile(r"[\u0900-\u097F]")
KINDS = ("native", "established loanword", "scientific / product name", "proper noun", "loanword", "native / shared with sunn hemp")


def _glossary():
    return json.load(open(C.PROJECT_ROOT / "data" / "i18n" / "glossary.json", encoding="utf-8"))


def _all_text(lang):
    ui = ui_strings(lang)
    kb = json.load(open(C.PROJECT_ROOT / "data" / "i18n" / f"kb_{lang}.json", encoding="utf-8"))
    return list(ui.values()) + list(kb.values())


def test_glossary_states_its_policy_and_that_it_needs_native_review():
    g = _glossary()
    assert g["_meta"]["needs_native_review"] is True and "NOT verified" in g["_meta"]["status"]
    assert len(g["_meta"]["policy"]) >= 4


def test_glossary_crop_names_are_exactly_what_the_app_shows():
    g = {c["id"]: c for c in _glossary()["crops"]}
    classes = json.load(open(C.METADATA_PATH))["classes"]
    assert set(g) == set(classes)
    for lang in ("en", "kn", "hi"):
        ui = ui_strings(lang)
        for c in classes:
            assert g[c][lang] == ui[f"crop.{c}"], (lang, c)


def test_moth_bean_and_jute_use_their_real_names():
    ui_kn, ui_hi = ui_strings("kn"), ui_strings("hi")
    assert ui_kn["crop.mothbeans"] == "ಮಡಕಿ ಕಾಳು" and "ಬೀನ್ಸ್" not in ui_kn["crop.mothbeans"]      # was the English 'moth beans' in Kannada letters
    assert "ಜೂಟ್" not in ui_kn["crop.jute"] and "पटसन" in ui_hi["crop.jute"]                      # native Hindi name next to the loanword


def test_every_glossary_term_is_well_formed_and_really_used_in_the_app():
    for e in _glossary()["terms"] + _glossary()["crops"]:
        assert KNR.search(e["kn"]) and HIR.search(e["hi"]) and e["en"], e
        assert e["kind_kn"] in KINDS and e["kind_hi"] in KINDS, e
    for e in _glossary()["terms"]:
        assert e["used_in_app"] == {"kn": True, "hi": True}, e["en"]                                # the glossary lists only words the app really uses


def test_glossary_covers_the_terrace_vocabulary():
    en = {e["en"] for e in _glossary()["terms"]}
    assert {"terrace farming", "contour", "bund", "gully", "soil erosion", "slope", "top soil"} <= en


# ------------------------------------------------------- the old word-for-word transliterations must not come back
KN_BANNED = ["ಮೋಥ್ ಬೀನ್ಸ್", "ಸೆಣಬು (ಜೂಟ್)", "ಸೈಡ್\u200cಬಾರ್", "ಸೆಷನ್", "ಐಪಿಎಂ", "ಮ್ಯಾಕ್ರೋ-ಎಫ್1"]
HI_BANNED_TOKENS = ["मल्चिंग", "मल्च", "ट्रैप", "डेटा", "डेटासेट", "स्कोर", "मोड", "साइडबार", "लोकेशन", "आईपीएम", "कॉन्फ़िगरेशन", "वैलिडेशन", "कास्टिंग"]


def _norm(t):
    return unicodedata.normalize("NFKC", t)


def test_kannada_has_no_english_in_kannada_letters_where_a_real_word_exists():
    for text in _all_text("kn"):
        for bad in KN_BANNED:
            assert _norm(bad) not in _norm(text), (bad, text[:80])
    for text in _all_text("kn"):                                                                      # pheromone always comes with its native description
        for m in re.finditer(_norm("ಫೆರೋಮೋನ್"), _norm(text)):
            assert _norm("ಲಿಂಗಾಕರ್ಷಕ") in _norm(text), text[:80]


def test_hindi_uses_real_words_for_mulch_trap_data_score_mode():
    for text in _all_text("hi"):
        t = _norm(text)
        for ok in ("(मल्चिंग)", "(क्रॉस-वैलिडेशन)"):                       # the real Hindi meaning comes first; the English term may follow in brackets
            t = t.replace(_norm(ok), " ")
        for bad in HI_BANNED_TOKENS:
            for m in re.finditer(re.escape(_norm(bad)), t):
                before, after = t[max(0, m.start() - 1):m.start()], t[m.end():m.end() + 1]
                if HIR.fullmatch(after or " ") or HIR.fullmatch(before or " "):
                    continue                                                                          # part of a longer word
                pytest.fail(f"{bad!r} found in: {text[:90]}")


def test_hindi_data_word_agrees_with_its_neighbours():
    for text in _all_text("hi"):
        assert not re.search(r"(का|की) आँकड़े\b", text), text[:90]


def test_no_bare_english_acronyms_in_native_text_on_the_farmer_screen():
    for lang in ("kn", "hi"):
        ui = ui_strings(lang)
        for key, text in ui.items():
            if key.startswith("s.") or key.startswith("v."):
                assert not re.search(r"\b(IPM|FAO|KVK|SHAP|NPK)\b", text), (lang, key)
