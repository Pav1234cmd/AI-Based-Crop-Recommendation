import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import pytest

from src.climate_service import Climatology, season_values
from src.i18n import t
from src.prediction import RecommenderSet
from src.simple_flow import build_simple_result
from src.ui_simple import month_text
from src.voice import LANG_CODES, build_speech, labels

_CLIM = Climatology((22, 24, 27, 28.5, 27.5, 25, 24, 24, 24.5, 24, 22.5, 21.5), (60,) * 12, (3, 5, 10, 45, 110, 80, 110, 140, 190, 160, 60, 15))   # synthetic
_SV = season_values(_CLIM, "kharif")
_WEATHER = {"values": {k: _SV[k] for k in ("temperature", "humidity", "rainfall")}, "clim": _CLIM, "source": "t", "approximate": False, "annual_rain_mm": _SV["annual_rain_mm"]}


@pytest.fixture(scope="module")
def result():
    return build_simple_result(_WEATHER, {}, "kharif", "high", 1.0, "rice", RecommenderSet.load())


@pytest.mark.parametrize("lang", ["en", "kn", "hi"])
def test_speech_script_is_clean_complete_and_in_the_right_language(result, lang):
    T = lambda k, **kw: t(k, lang, **kw)
    crop_name = lambda c: T(f"crop.{c}")
    text = build_speech(result, T, crop_name, lambda m: month_text(T, m))
    assert "{" not in text and "}" not in text                                             # no unfilled placeholders
    assert not any(unicodedata.category(ch) in ("So", "Sk") for ch in text)                # no emoji / symbols for the speech engine to read out
    for it in result["items"]:
        assert crop_name(it["crop"]) in text
    assert crop_name("rice") in text and T("v.say.outro")[:12] in text                     # the farmer's own crop verdict and the closing caution
    assert len(text) < 1500 and text.count(".") >= len(result["items"]) + 2
    if lang != "en":
        script = re.compile(r"[\u0C80-\u0CFF]" if lang == "kn" else r"[\u0900-\u097F]")
        assert len(script.findall(text)) > 60


def test_language_codes_and_labels_cover_all_browser_messages():
    assert LANG_CODES == {"en": "en-IN", "kn": "kn-IN", "hi": "hi-IN"}
    T = lambda k, **kw: t(k, "kn", **kw)
    lab = labels(T, "ಕನ್ನಡ")
    assert set(lab) == {"tap", "listening", "unsupported", "denied", "no_speech", "network", "error", "listen", "stop", "no_voice", "speaking"}
    assert all(lab.values()) and "ಕನ್ನಡ" in lab["no_voice"]


def test_component_file_exists_and_uses_text_not_html_for_display():
    src = (Path(__file__).resolve().parent.parent / "src" / "voice_component" / "index.html").read_text(encoding="utf-8")
    assert "textContent" in src and ".innerHTML" not in src and "eval(" not in src and "document.write" not in src
    assert "webkitSpeechRecognition" in src and "speechSynthesis" in src and "streamlit:setComponentValue" in src


JS_DIR = Path(__file__).resolve().parent / "js"


@pytest.mark.skipif(shutil.which("node") is None or not (JS_DIR / "node_modules" / "jsdom").exists(),
                    reason="Browser-component tests need Node.js and `npm install` in tests/js (optional)")
def test_browser_component_in_simulated_browser():
    proc = subprocess.run(["node", "--test"], cwd=JS_DIR, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]
    assert re.search(r"# pass (\d+)", proc.stdout) and int(re.search(r"# pass (\d+)", proc.stdout).group(1)) >= 15
