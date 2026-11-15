"""Understand what a farmer SAYS (English / Kannada / Hindi) - plain Python, no audio code, fully testable.

The browser turns speech into text; this module turns text into app actions:
    parse_answers(text)  -> season / water / land size / crop / language / 'show crops' / 'yes'
    clean_place(text)    -> the place name inside "my farm is in Tumakuru"
    find_place(text)     -> offline lookup (Karnataka districts + major cities, names in 3 scripts)
    voice_place_search() -> offline lookup first, then the online geocoder

Design rules: phrases from ALL three languages are always accepted (farmers mix languages and speech engines return Latin or native script);
nothing is guessed - an utterance that matches nothing is reported as 'not understood'; numbers outside a sensible range are ignored.
Speech recognition itself can mishear, so the app always shows what was heard and what was understood, and every control still works by tapping.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from .config import KB_DIR

# --------------------------------------------------------------------------------------- normalisation
_DIGITS = {**{0x0966 + i: ord("0") + i for i in range(10)}, **{0x0CE6 + i: ord("0") + i for i in range(10)}}   # Devanagari + Kannada digits
_PUNCT = re.compile(r"[!\"#$%&'()*+,/:;<=>?@\[\\\]^_`{|}~\-–—।॥“”‘’…]")
_DEVA, _KANN = re.compile(r"[\u0900-\u097F]"), re.compile(r"[\u0C80-\u0CFF]")


def normalize(text: str | None) -> str:
    t = unicodedata.normalize("NFKC", text or "").translate(_DIGITS).lower()
    t = re.sub(r"[\u200b-\u200d\ufeff]", "", t)
    t = _PUNCT.sub(" ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)           # keep the decimal point in 2.5
    return re.sub(r"\s+", " ", t).strip()


def _latin(s: str) -> bool:
    return all(ord(c) < 128 for c in s)


def contains(text: str, tokens: list[str], phrase: str) -> bool:
    """Phrase match that respects each script: Latin = whole words; Devanagari = whole token; Kannada = token prefix (suffixes attach)."""
    p = normalize(phrase)
    if not p:
        return False
    if _latin(p):
        return re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", text) is not None
    if " " in p:
        return p in text
    if _DEVA.search(p):
        return p in tokens
    stem = p[:-1] if p.endswith("\u0cc1") and len(p) >= 4 else p      # Kannada: final 'u' changes when endings attach (ತುಮಕೂರು -> ತುಮಕೂರಿನಲ್ಲಿ)
    return any(t.startswith(stem) for t in tokens)


def _first(text, tokens, table: dict) -> str | None:
    """Key of the table whose LONGEST phrase matches (so 'water melon' beats 'melon')."""
    best, best_len = None, 0
    for key, phrases in table.items():
        for ph in phrases:
            if len(ph) > best_len and contains(text, tokens, ph):
                best, best_len = key, len(ph)
    return best


# ------------------------------------------------------------------------------------------ vocabulary
SEASONS = {
    "kharif": ["kharif", "kharip", "khareef", "monsoon season", "monsoon", "rainy season", "ಖಾರಿಫ್", "ಖಾರಿಫ", "ಮುಂಗಾರು", "ಮಳೆಗಾಲ", "खरीफ", "खारिफ", "मानसून", "बरसात"],
    "rabi": ["rabi", "rabbi", "winter season", "winter", "ರಬಿ", "ರಬ್ಬಿ", "ಹಿಂಗಾರು", "ಚಳಿಗಾಲ", "रबी", "रबि", "सर्दी"],
    "zaid": ["zaid", "zayed", "jayad", "zayad", "summer", "ಜಾಯಿದ್", "ಜೈದ್", "ಬೇಸಿಗೆ", "जायद", "ज़ायद", "गर्मी"],
}
WATER = {
    "low": ["rain only", "only rain", "rainfed", "rain fed", "no irrigation", "dry land", "dryland", "only rainwater",
            "ಮಳೆ ಮಾತ್ರ", "ಮಳೆಯಾಶ್ರಿತ", "ಮಳೆ ನೀರು ಮಾತ್ರ", "ನೀರಾವರಿ ಇಲ್ಲ", "ಮಳೆಯ ಮೇಲೆ",
            "सिर्फ बारिश", "सिर्फ़ बारिश", "केवल बारिश", "बारिश के भरोसे", "बारिश का पानी", "सिंचाई नहीं", "असिंचित", "बारानी"],
    "medium": ["some irrigation", "little irrigation", "some water", "well water", "my well", "open well", "canal", "from a well",
               "ಸ್ವಲ್ಪ ನೀರಾವರಿ", "ಸ್ವಲ್ಪ ನೀರು", "ಬಾವಿ", "ಕಾಲುವೆ", "कुछ सिंचाई", "थोड़ी सिंचाई", "थोड़ा पानी", "कुआं", "कुआँ", "नहर"],
    "high": ["plenty of water", "plenty water", "lot of water", "lots of water", "good irrigation", "full irrigation", "enough water", "assured irrigation",
             "ಸಾಕಷ್ಟು ನೀರು", "ಹೆಚ್ಚು ನೀರು", "ಸಾಕಷ್ಟು ನೀರಾವರಿ", "भरपूर पानी", "बहुत पानी", "पर्याप्त पानी", "पूरी सिंचाई", "अच्छी सिंचाई"],
}
CROPS = {
    "rice": ["rice", "paddy", "ಭತ್ತ", "ಅಕ್ಕಿ", "धान", "चावल"], "maize": ["maize", "corn", "ಮೆಕ್ಕೆಜೋಳ", "ಮೆಕ್ಕೆ ಜೋಳ", "ಗೋವಿನ ಜೋಳ", "मक्का", "भुट्टा"],
    "chickpea": ["chickpea", "chick pea", "chana", "bengal gram", "ಕಡಲೆ", "चना", "चने"], "kidneybeans": ["kidney bean", "kidney beans", "rajma", "ರಾಜ್ಮಾ", "ರಾಜ್ಮ", "राजमा"],
    "pigeonpeas": ["pigeon pea", "pigeon peas", "pigeonpea", "arhar", "toor", "tur dal", "red gram", "ತೊಗರಿ", "अरहर", "तुअर", "तूर"],
    "mothbeans": ["moth bean", "moth beans", "mothbean", "ಮಡಕಿ ಕಾಳು", "ಮಡಕಿಕಾಳು", "ಮಡಿಕೆ ಕಾಳು", "ಮಡಕೆ ಕಾಳು", "ಮೋಥ್", "मोठ"],
    "mungbean": ["mung bean", "mung beans", "mungbean", "moong", "green gram", "ಹೆಸರು ಕಾಳು", "ಹೆಸರುಕಾಳು", "मूंग", "मूँग"],
    "blackgram": ["black gram", "blackgram", "urad", "urd", "ಉದ್ದು", "ಉದ್ದಿನ", "उड़द", "उरद"], "lentil": ["lentil", "lentils", "masoor", "ಮಸೂರ", "मसूर"],
    "pomegranate": ["pomegranate", "ದಾಳಿಂಬೆ", "अनार"], "banana": ["banana", "ಬಾಳೆ", "केला", "केले"], "mango": ["mango", "ಮಾವು", "ಮಾವಿನ", "आम"],
    "grapes": ["grapes", "grape", "ದ್ರಾಕ್ಷಿ", "अंगूर"], "watermelon": ["watermelon", "water melon", "ಕಲ್ಲಂಗಡಿ", "तरबूज", "तरबूज़"],
    "muskmelon": ["muskmelon", "musk melon", "cantaloupe", "melon", "ಕರಬೂಜ", "ಖರಬೂಜ", "खरबूजा", "खरबूज", "खरबूजे"],
    "apple": ["apple", "ಸೇಬು", "सेब"], "orange": ["orange", "ಕಿತ್ತಳೆ", "संतरा", "संतरे"], "papaya": ["papaya", "ಪಪ್ಪಾಯಿ", "ಪಪ್ಪಾಯ", "पपीता"],
    "coconut": ["coconut", "ತೆಂಗು", "ತೆಂಗಿನ", "नारियल"], "cotton": ["cotton", "ಹತ್ತಿ", "कपास"], "jute": ["jute", "ಸೆಣಬು", "ಜೂಟ್", "जूट", "पटसन"],
    "coffee": ["coffee", "ಕಾಫಿ", "कॉफी", "कॉफ़ी"],
}
SLOPES = {
    "steep_terraced": ["terrace", "terraces", "terraced", "terrace farming", "step farming", "ಮೆಟ್ಟಿಲು", "ಮೆಟ್ಟಿಲು ಬೇಸಾಯ", "सीढ़ीदार", "सीढ़ीनुमा", "सीढ़ी"],
    "gentle": ["gentle slope", "slight slope", "little slope", "small slope", "ಸ್ವಲ್ಪ ಇಳಿಜಾರು", "ಸಣ್ಣ ಇಳಿಜಾರು", "ಮಂದ ಇಳಿಜಾರು", "हल्की ढलान", "हल्का ढाल", "थोड़ी ढलान", "हल्की ढाल"],
    "steep": ["steep", "hill", "hilly", "hillside", "mountain", "sloping", "slope", "ಇಳಿಜಾರು", "ಗುಡ್ಡ", "ಬೆಟ್ಟ", "ಗುಡ್ಡಗಾಡು", "ಬೆಟ್ಟದ", "ढलान", "पहाड़ी", "पहाड़", "ढाल"],
    "flat": ["flat land", "flat", "plain land", "level land", "ಸಮತಟ್ಟು", "ಸಮತಟ್ಟಾದ", "ಸಮತಲ", "समतल", "सपाट"],
}
LANGUAGES = {"en": ["english", "ಇಂಗ್ಲಿಷ್", "ಇಂಗ್ಲೀಷ್", "अंग्रेज़ी", "अंग्रेजी", "इंग्लिश"], "kn": ["kannada", "ಕನ್ನಡ", "कन्नड़", "कन्नड"],
             "hi": ["hindi", "ಹಿಂದಿ", "हिंदी", "हिन्दी"]}
GO = ["show crops", "show me", "best crops", "show best", "find crops", "find best", "recommend", "suggest", "go ahead", "submit", "search",
      "ತೋರಿಸಿ", "ತೋರಿಸು", "ಶಿಫಾರಸು", "ಹುಡುಕಿ", "ಸೂಚಿಸಿ", "दिखाओ", "दिखाइए", "दिखाएं", "दिखाएँ", "बताओ", "बताइए", "बताएं", "सुझाव", "सुझाओ", "खोजो"]
CONFIRM = ["yes", "yeah", "okay", "ok", "correct", "right", "confirm", "sure", "ಹೌದು", "ಸರಿ", "ಒಪ್ಪಿಗೆ", "हाँ", "हां", "ठीक", "सही"]
UNITS = {"acre": ["acre", "acres", "ಎಕರೆ", "ಎಕರೆಗಳು", "एकड़", "एकड", "एकर"], "hectare": ["hectare", "hectares", "ಹೆಕ್ಟೇರ್", "हेक्टेयर", "हेक्टर"]}

NUMBERS = {
    **{w: float(i) for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                                         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])},
    "thirty": 30.0, "forty": 40.0, "fifty": 50.0,
    "ಒಂದು": 1.0, "ಎರಡು": 2.0, "ಮೂರು": 3.0, "ನಾಲ್ಕು": 4.0, "ಐದು": 5.0, "ಆರು": 6.0, "ಏಳು": 7.0, "ಎಂಟು": 8.0, "ಒಂಬತ್ತು": 9.0, "ಹತ್ತು": 10.0,
    "ಹನ್ನೊಂದು": 11.0, "ಹನ್ನೆರಡು": 12.0, "ಹದಿನೈದು": 15.0, "ಇಪ್ಪತ್ತು": 20.0, "ಮೂವತ್ತು": 30.0, "ಐವತ್ತು": 50.0,
    "ಒಂದೂವರೆ": 1.5, "ಎರಡೂವರೆ": 2.5, "ಮೂರೂವರೆ": 3.5, "ಅರ್ಧ": 0.5,
    "एक": 1.0, "दो": 2.0, "तीन": 3.0, "चार": 4.0, "पांच": 5.0, "पाँच": 5.0, "छह": 6.0, "छः": 6.0, "छे": 6.0, "सात": 7.0, "आठ": 8.0, "नौ": 9.0, "दस": 10.0,
    "ग्यारह": 11.0, "बारह": 12.0, "पंद्रह": 15.0, "बीस": 20.0, "पच्चीस": 25.0, "तीस": 30.0, "पचास": 50.0,
    "डेढ़": 1.5, "डेढ": 1.5, "ढाई": 2.5, "आधा": 0.5, "आधी": 0.5, "आधे": 0.5, "half": 0.5,
}
NUMBERS = {normalize(k): v for k, v in NUMBERS.items()}
SAADHE = {normalize(w) for w in ("साढ़े", "साढे")}
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _spans(tokens: list[str]) -> list[tuple[int, int, float]]:
    """(start, end_exclusive, value) for every number written as digits or spoken in words."""
    out, i, n = [], 0, len(tokens)
    while i < n:
        t = tokens[i]
        start, val = i, None
        if _NUM_RE.fullmatch(t):
            val, i = float(t), i + 1
        elif t in SAADHE and i + 1 < n and tokens[i + 1] in NUMBERS:
            val, i = NUMBERS[tokens[i + 1]] + 0.5, i + 2
        elif t in NUMBERS:
            val, i = NUMBERS[t], i + 1
            while i < n and tokens[i] in NUMBERS and NUMBERS[tokens[i]] < 10 <= val and val % 10 == 0:    # 'twenty five'
                val, i = val + NUMBERS[tokens[i]], i + 1
        else:
            i += 1
            continue
        if tokens[i:i + 3] == ["and", "a", "half"]:
            val, i = val + 0.5, i + 3
        out.append((start, i, val))
    return out


def _unit(token: str) -> str | None:
    for unit, phrases in UNITS.items():
        for ph in phrases:
            p = normalize(ph)
            if token == p or (not _latin(p) and not _DEVA.search(p) and token.startswith(p)):
                return unit
    return None


def parse_land(text: str) -> tuple[float, str] | None:
    """'two and a half acres' / '2.5 एकड़' / 'ಎರಡು ಎಕರೆ' -> (2.5, 'acre'). None unless a sensible number sits next to a unit."""
    tokens = normalize(text).split()
    spans = _spans(tokens)
    for i, tok in enumerate(tokens):
        unit = _unit(tok)
        if unit is None:
            continue
        for (a, b, v) in spans:
            if b == i and 0.1 <= v <= 1000:
                return v, unit
    return None


# ------------------------------------------------------------------------------------------------ intents
@dataclass
class Intent:
    season: str | None = None
    water: str | None = None
    area: float | None = None
    unit: str | None = None
    crop: str | None = None
    slope: str | None = None
    language: str | None = None
    go: bool = False
    confirm: bool = False
    items: list = field(default_factory=list)          # [(slot, value)] in a fixed order, for 'Understood: ...'

    @property
    def understood(self) -> bool:
        return bool(self.items)


def parse_answers(text: str | None) -> Intent:
    norm = normalize(text)
    toks = norm.split()
    it = Intent()
    if not norm:
        return it
    short = len(toks) <= 4
    it.language = _first(norm, toks, LANGUAGES) if short else None
    it.season = _first(norm, toks, SEASONS)
    it.water = _first(norm, toks, WATER)
    land = parse_land(norm)
    if land:
        it.area, it.unit = land
    it.crop = _first(norm, toks, CROPS)
    it.slope = _first(norm, toks, SLOPES)
    it.go = any(contains(norm, toks, p) for p in GO)
    it.confirm = any(contains(norm, toks, p) for p in CONFIRM) and not (it.season or it.water or it.crop or it.go)
    for slot, val in (("language", it.language), ("season", it.season), ("water", it.water), ("land", (it.area, it.unit) if it.area else None),
                      ("crop", it.crop), ("slope", it.slope), ("go", True if it.go else None), ("confirm", True if it.confirm else None)):
        if val is not None:
            it.items.append((slot, val))
    return it


# -------------------------------------------------------------------------------------------------- places
_PLACE_PREFIX = [
    r"^(?:my\s+)?(?:farm|village|town|place|land|field)\s+(?:is\s+)?(?:in|at|near)\s+", r"^i\s+(?:am|live)\s+(?:from|in|at)\s+", r"^it\s+is\s+(?:in|at)\s+",
    r"^(?:in|at|near)\s+", r"^ನನ್ನ\s+(?:ಹೊಲ|ಊರು|ಹಳ್ಳಿ|ಗ್ರಾಮ|ಜಮೀನು)\s*", r"^मेरा\s+(?:खेत|गाँव|गांव|शहर|कस्बा)\s+", r"^मैं\s+"]
_PLACE_SUFFIX = [r"\s+(?:ನಲ್ಲಿ|ನಲ್ಲಿದೆ|ಇದೆ|ಹತ್ತಿರ|ಬಳಿ)$", r"\s+(?:में\s+है|में|के\s+पास|से\s+हूँ|से\s+हूं|है)$", r"\s+(?:please|thanks|thank you)$"]


def clean_place(text: str | None) -> str:
    t = normalize(text)
    for rx in _PLACE_PREFIX:
        t = re.sub(rx, "", t)
    for rx in _PLACE_SUFFIX:
        t = re.sub(rx, "", t)
    return t.strip()


@lru_cache(maxsize=1)
def _gazetteer() -> list[dict]:
    return json.loads((KB_DIR / "places_in.json").read_text(encoding="utf-8"))["places"]


def find_place(text: str | None) -> dict | None:
    """Offline match of a spoken/typed place against the gazetteer; the longest matching alias wins."""
    norm = normalize(text)
    toks = norm.split()
    best, best_len = None, 0
    for p in _gazetteer():
        for alias in p["en"] + p["kn"] + p["hi"]:
            if len(normalize(alias)) > best_len and contains(norm, toks, alias):
                best, best_len = p, len(normalize(alias))
    return best


def place_to_location(p: dict):
    from .location_service import Location
    return Location(p["lat"], p["lon"], f"{p['en'][0]}, {p['state']}, India", "geocoded", country="India", admin1=p["state"])


_PLACE_STOP = {normalize(w) for w in (
    "district", "dist", "taluk", "taluka", "tq", "city", "town", "village", "state", "india", "near", "at", "in", "of", "the", "my", "farm", "is", "from", "am", "i",
    "ಜಿಲ್ಲೆ", "ತಾಲ್ಲೂಕು", "ತಾಲೂಕು", "ಕರ್ನಾಟಕ", "ಭಾರತ", "ರಾಜ್ಯ", "ಶಹರ", "ಊರು", "जिला", "ज़िला", "तालुका", "कर्नाटक", "भारत", "राज्य", "शहर", "गांव", "गाँव")}


def _is_exact(text: str, hit: dict) -> bool:
    """True when the farmer said ONLY this place (plus words like 'district' or the state). Anything extra (e.g. a village inside the district) is not exact."""
    t = normalize(text)
    aliases = sorted((normalize(a) for a in hit["en"] + hit["kn"] + hit["hi"]), key=len, reverse=True)
    for a in aliases:
        if " " in a:
            t = t.replace(a, " ")
    state = {normalize(w) for w in hit["state"].split()}
    for tok in t.split():
        if tok in _PLACE_STOP or tok in state:
            continue
        if any(contains(tok, [tok], a) for a in aliases if " " not in a):
            continue
        return False
    return True


def voice_place_search(text: str, geocode_fn=None) -> tuple[list, str]:
    """Locations for a spoken place. Returns (candidates, how): how in {'offline', 'online', 'none'}.
    1) the offline gazetteer, but only when the farmer said just that place;
    2) the online geocoder with the cleaned text, then 'Place, rest' (engines often drop the comma), then the first word;
    3) the offline match as a safety net (e.g. the village is unknown or the service is down - the label shows which place was used)."""
    from .location_service import LocationError
    cleaned = clean_place(text)
    hit = find_place(cleaned) or find_place(text)
    if hit and _is_exact(cleaned or normalize(text), hit):
        return [place_to_location(hit)], "offline"
    if geocode_fn is not None and cleaned:
        words = cleaned.split()
        attempts = [cleaned]
        if len(words) > 1:
            attempts += [f"{words[0]}, {' '.join(words[1:])}", words[0]]
        for q in attempts:
            try:
                cands = geocode_fn(q)
                if cands:
                    return list(cands), "online"
            except LocationError:
                continue
    if hit:
        return [place_to_location(hit)], "offline"
    return [], "none"


# ------------------------------------------------------------------------------------------- terrace garden (roof / balcony)
G_SUN = {
    "full": ["full sun", "lots of sun", "bright sun", "sunny", "ಪೂರ್ಣ ಬಿಸಿಲು", "ಹೆಚ್ಚು ಬಿಸಿಲು", "ಚೆನ್ನಾಗಿ ಬಿಸಿಲು", "पूरी धूप", "तेज़ धूप", "खूब धूप", "भरपूर धूप"],
    "partial": ["partial sun", "part sun", "partial shade", "some sun", "half sun", "ಸ್ವಲ್ಪ ಬಿಸಿಲು", "ಅರ್ಧ ಬಿಸಿಲು", "ಭಾಗಶಃ ಬಿಸಿಲು", "आंशिक धूप", "थोड़ी धूप", "कम धूप", "आधी धूप"],
    "shade": ["mostly shade", "shade", "shady", "no sun", "ನೆರಳು", "ಬಿಸಿಲು ಇಲ್ಲ", "ज़्यादातर छाया", "छाया", "छांव", "धूप नहीं"]}
G_SIZE = {
    "small": ["small pots", "small pot", "small containers", "tiny pots", "ಸಣ್ಣ ಕುಂಡ", "छोटे गमले", "छोटा गमला", "छोटे कंटेनर"],
    "medium": ["medium pots", "medium pot", "medium containers", "grow bags", "grow bag", "ಮಧ್ಯಮ ಕುಂಡ", "ಬೆಳೆಯುವ ಚೀಲ", "ಗ್ರೋ ಬ್ಯಾಗ್", "मध्यम गमले", "ग्रो बैग", "बीच के गमले"],
    "large": ["large containers", "large container", "big containers", "large drums", "big drums", "large pots", "big pots", "ದೊಡ್ಡ ಕುಂಡ", "ದೊಡ್ಡ ಡ್ರಮ್", "ದೊಡ್ಡ ಪಾತ್ರೆ", "बड़े गमले", "बड़ा गमला", "बड़े कंटेनर", "बड़े ड्रम"],
    "very_large": ["raised beds", "raised bed", "very large containers", "ಎತ್ತರದ ಮಡಿ", "ಅತಿ ದೊಡ್ಡ", "ऊँची क्यारी", "ऊंची क्यारी", "ऊँची क्यारियाँ", "ऊंची क्यारियां", "बहुत बड़े"]}
G_EFFORT = {
    "daily": ["every day", "everyday", "daily", "ಪ್ರತಿದಿನ", "ದಿನಾ", "रोज़", "हर दिन", "प्रतिदिन"],
    "some": ["every two days", "every 2 days", "every three days", "every 3 days", "alternate days", "every few days", "twice a week", "ಎರಡು ದಿನಕ್ಕೊಮ್ಮೆ", "ಮೂರು ದಿನಕ್ಕೊಮ್ಮೆ", "ಎರಡು ಮೂರು ದಿನ", "दो दिन में", "तीन दिन में", "हर दो दिन", "कुछ दिन में"],
    "rare": ["once a week", "rarely", "weekly", "not often", "ಅಪರೂಪ", "ವಾರಕ್ಕೊಮ್ಮೆ", "कभी-कभी", "कभी कभी", "हफ़्ते में एक बार", "सप्ताह में एक बार", "कम बार"]}
G_ROOF = {
    "strong": ["strong roof", "roof is strong", "roof is fine", "engineer said", "ಗಟ್ಟಿ ಮಾಳಿಗೆ", "ಮಾಳಿಗೆ ಗಟ್ಟಿ", "मज़बूत छत", "छत मज़बूत"],
    "weak": ["weak roof", "old roof", "roof is weak", "light roof", "ದುರ್ಬಲ ಮಾಳಿಗೆ", "ಹಳೆಯ ಮಾಳಿಗೆ", "ಮಾಳಿಗೆ ದುರ್ಬಲ", "कमज़ोर छत", "पुरानी छत", "छत कमज़ोर"]}
G_EXP = {
    "beginner": ["beginner", "new to gardening", "first time", "novice", "ಹೊಸಬ", "ಹೊಸದಾಗಿ", "ಮೊದಲ ಬಾರಿ", "नौसिखिया", "नया हूँ", "पहली बार", "शुरुआती"],
    "some": ["some experience", "little experience", "intermediate", "ಸ್ವಲ್ಪ ಅನುಭವ", "थोड़ा अनुभव", "कुछ अनुभव"],
    "experienced": ["experienced", "expert", "advanced", "ಅನುಭವಿ", "अनुभवी"]}
G_GOALS = {
    "leafy": ["leafy greens", "leafy vegetables", "leafy", "greens", "ಸೊಪ್ಪು", "पत्तेदार सब्ज़ियाँ", "पत्तेदार सब्ज़ी", "पत्तेदार", "साग"],
    "fruit_veg": ["fruiting vegetables", "vegetables", "tomatoes", "tomato", "chillies", "chilli", "brinjal", "ಟೊಮೆಟೊ", "ಮೆಣಸಿನಕಾಯಿ", "ಬದನೆಕಾಯಿ", "ತರಕಾರಿ", "टमाटर", "मिर्च", "बैंगन", "सब्ज़ी", "सब्ज़ियाँ"],
    "climber": ["climbers", "climber", "beans", "gourds", "cucumber", "ಬಳ್ಳಿ", "ಬೀನ್ಸ್", "ಸೋರೆಕಾಯಿ", "ಸೌತೆಕಾಯಿ", "बेल", "फलियाँ", "लौकी", "खीरा"],
    "root": ["root vegetables", "roots", "radish", "carrot", "beetroot", "ಗಡ್ಡೆ", "ಮೂಲಂಗಿ", "ಕ್ಯಾರೆಟ್", "जड़ वाली", "जड़ें", "मूली", "गाजर"],
    "herb": ["herbs", "herb", "tulsi", "mint", "ಗಿಡಮೂಲಿಕೆ", "ತುಳಸಿ", "ಪುದೀನ", "जड़ी-बूटी", "जड़ी बूटी", "तुलसी", "पुदीना"],
    "flower": ["flowers", "flower", "ಹೂವು", "फूल"],
    "fruit": ["fruit plants", "fruit trees", "fruits", "fruit", "ಹಣ್ಣಿನ ಗಿಡ", "ಹಣ್ಣು", "फलदार", "फल के पौधे", "फल"]}
G_SHOW = ["show plants", "what can i grow", "which plants", "ಗಿಡಗಳನ್ನು ತೋರಿಸಿ", "पौधे दिखाओ", "पौधे बताओ"]


@dataclass
class GardenIntent:
    sun: str | None = None
    size: str | None = None
    effort: str | None = None
    roof: str | None = None
    experience: str | None = None
    season: str | None = None
    goals: list = field(default_factory=list)
    items: list = field(default_factory=list)          # [(slot, value)] for the 'Understood: ...' line

    @property
    def understood(self) -> bool:
        return bool(self.items)


def parse_garden(text: str | None) -> GardenIntent:
    """'full sun, large containers, water every day, leafy greens, beginner' (or the Kannada / Hindi equivalent) -> a GardenIntent."""
    norm = normalize(text)
    toks = norm.split()
    it = GardenIntent()
    if not norm:
        return it
    it.sun, it.size, it.effort = _first(norm, toks, G_SUN), _first(norm, toks, G_SIZE), _first(norm, toks, G_EFFORT)
    it.roof, it.experience, it.season = _first(norm, toks, G_ROOF), _first(norm, toks, G_EXP), _first(norm, toks, SEASONS)
    rest = norm                                                         # goals: longest phrases first, each match removed so 'leafy vegetables' is not also 'vegetables'
    for _, key, ph in sorted(((len(normalize(p)), k, p) for k, phs in G_GOALS.items() for p in phs), reverse=True):
        if contains(rest, rest.split(), ph):
            if key not in it.goals:
                it.goals.append(key)
            rest = rest.replace(normalize(ph), " ")
    for slot, val in (("sun", it.sun), ("size", it.size), ("effort", it.effort), ("roof", it.roof), ("season", it.season), ("experience", it.experience)):
        if val:
            it.items.append((slot, val))
    it.items += [("goal", g) for g in it.goals]
    return it
