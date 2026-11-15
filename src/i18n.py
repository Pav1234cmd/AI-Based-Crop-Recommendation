"""Multilingual support: English (en), Kannada (kn), Hindi (hi).

Two translation layers, both with automatic fallback to English (never a crash, never an invented string):
  1. UI strings   : data/i18n/ui_<lang>.json   {key: text}             -> t(key, lang, **format_args)
  2. Knowledge base: data/i18n/kb_<lang>.json  {English text: text}    -> translate_kb(obj, lang)
     The knowledge-base JSON files stay in English (single source of truth); translations are looked up by exact
     English text, so edits to the English text simply show English until the translation is updated.

Translations were written for this project and should be reviewed by a native speaker with agricultural
knowledge before real-world use (see README).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .config import KB_DIR, PROJECT_ROOT

I18N_DIR = PROJECT_ROOT / "data" / "i18n"
LANGS = {"en": "English", "kn": "ಕನ್ನಡ", "hi": "हिन्दी"}
DEFAULT_LANG = "en"
_KB_FILES = ("organic_farming.json", "organic_fertilizers.json", "organic_methods.json", "terrace_farming.json", "terrace_garden.json")


@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    path = I18N_DIR / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def ui_strings(lang: str) -> dict:
    return _load(f"ui_{lang}.json")


def t(key: str, lang: str = DEFAULT_LANG, **kw) -> str:
    """Translate a UI key; falls back to English, then to the key itself."""
    s = ui_strings(lang).get(key) or ui_strings(DEFAULT_LANG).get(key)
    if s is None:
        return key
    if not kw:
        return s
    try:
        return s.format(**kw)
    except (KeyError, IndexError, ValueError):
        return s


def translate_kb(obj, lang: str):
    """Recursively translate every string inside a knowledge-base structure (dict keys are left untouched)."""
    if lang == DEFAULT_LANG:
        return obj
    table = _load(f"kb_{lang}.json")

    def rec(o):
        if isinstance(o, str):
            return table.get(o, o)
        if isinstance(o, list):
            return [rec(x) for x in o]
        if isinstance(o, dict):
            return {k: rec(v) for k, v in o.items()}
        return o
    return rec(obj)


def kb_strings() -> list[str]:
    """All unique translatable English strings in the knowledge base (excluding _meta and sources)."""
    out: dict[str, None] = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k not in ("_meta", "sources"):
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and o.strip():
            out.setdefault(o)
    for f in _KB_FILES:
        walk(json.loads((Path(KB_DIR) / f).read_text(encoding="utf-8")))
    return list(out)


def kb_coverage(lang: str) -> dict:
    table = _load(f"kb_{lang}.json")
    strings = kb_strings()
    missing = [s for s in strings if s not in table]
    return {"lang": lang, "total": len(strings), "translated": len(strings) - len(missing), "missing": missing}


def placeholders(text: str) -> set[str]:
    return set(re.findall(r"\{(\w+)\}", text))
