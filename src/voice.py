"""Voice control glue: browser microphone / read-aloud component + the text that gets read aloud.

* listen()        - microphone button; returns each NEW utterance once as {"id", "text", "lang"} (or None)
* speak_button()  - 'Listen' button that reads text aloud in the farmer's language
* build_speech()  - the short, jargon-free script that is read aloud (pure function, tested)

Uses the browser's own speech engines (Web Speech API): no key, no download, no server. Limits (shown in the README): Chrome/Edge recommended,
speech recognition needs internet, read-aloud needs an installed voice for the language (Kannada voices are missing on some PCs), and recognition can mishear -
so the app always shows what it heard and understood, and every control still works by tapping.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

SS = st.session_state
LANG_CODES = {"en": "en-IN", "kn": "kn-IN", "hi": "hi-IN"}
COMPONENT_DIR = Path(__file__).resolve().parent / "voice_component"
_component = None


def _comp():
    global _component
    if _component is None:
        _component = components.declare_component("crop_voice", path=str(COMPONENT_DIR))
    return _component


def labels(T, language_name: str = "") -> dict:
    return {"tap": T("v.tap"), "listening": T("v.listening"), "unsupported": T("v.unsupported"), "denied": T("v.denied"), "no_speech": T("v.no_speech"),
            "network": T("v.network"), "error": T("v.error"), "listen": T("v.listen"), "stop": T("v.stop"),
            "no_voice": T("v.no_voice", language=language_name), "speaking": T("v.speaking")}


def listen(T, lang: str, key: str) -> dict | None:
    """Microphone button. Returns a NEW utterance once ({'id','text','lang'}), otherwise None."""
    injected = SS.get("_test_voice_inject", {}).pop(key, None)         # automated tests simulate speech here (no microphone in CI)
    val = injected if injected is not None else _comp()(mode="listen", lang=LANG_CODES.get(lang, "en-IN"), labels=labels(T), key=key, default=None)
    if not isinstance(val, dict) or not val.get("text"):
        return None
    seen = f"_voice_seen_{key}"
    if val.get("id") == SS.get(seen):
        return None
    SS[seen] = val.get("id")
    return val


def speak_button(T, lang: str, text: str, language_name: str, key: str) -> None:
    _comp()(mode="speak", lang=LANG_CODES.get(lang, "en-IN"), labels=labels(T, language_name), text=text, key=key, default=None)


# ------------------------------------------------------------------------------------ what is read aloud
def _plain(s: str) -> str:
    """Remove emoji / symbols so the speech engine does not read them out ('check mark', 'warning sign'...)."""
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("So", "Sk", "Cs") and ch not in "\ufe0f\u200d")
    return re.sub(r"\s+", " ", s).strip()


def _sentence(s: str) -> str:
    s = _plain(s).rstrip(" .;,:")
    return (s + ".") if s else ""


def build_speech(res: dict, T, crop_name, month_text) -> str:
    """Short script: top crops with sowing time, water need and whether the checks agree; the farmer's own crop verdict; a closing caution."""
    parts = [_sentence(T("v.say.intro"))]
    for it in res["items"]:
        if it.get("perennial"):
            sow = T("s.sow_long")
        elif it.get("best_start_months"):
            sow = T("s.sow", months=month_text(it["best_start_months"]))
        else:
            sow = T("s.sow_na")
        water = T("s.water_need", level=T("lvl." + it["water_need"])) if it.get("water_need") else ""
        bucket = (it.get("slope") or {}).get("bucket")
        slope_txt = _plain(T("s.slope_tag." + bucket)) if res.get("land_slope", "flat") != "flat" and bucket in ("fine", "care", "poor") else ""
        trust = _plain(T("s.trust." + it["agreement"])) + (". " + slope_txt if slope_txt else "")
        parts.append(_sentence(T("v.say.crop", n=it["final_rank"], crop=crop_name(it["crop"]), sow=_plain(sow).rstrip(" ."), water=_plain(water).rstrip(" ."),
                                 trust=trust)).replace("..", ".").replace(". .", "."))
    a = res.get("asked")
    if a:
        parts.append(_sentence(T("v.say.yours", crop=crop_name(a["crop"]), verdict=_plain(T("s.verdict." + a["verdict"])))))
    parts.append(_sentence(T("v.say.outro")))
    return " ".join(p for p in parts if p)
