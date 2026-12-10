"""Streamlit app - AI-Based Smart Crop Recommendation and Organic Farming Guidance System.
Languages: English / ಕನ್ನಡ (Kannada) / हिन्दी (Hindi).

Start it with ANY of:   python app.py      |      streamlit run app.py      |      run.bat / run.sh
The browser opens automatically.
"""
from __future__ import annotations

import sys
from pathlib import Path

# `python app.py` (e.g. VS Code's Run button): start the Streamlit server ourselves and open the browser.
# Skipped when Streamlit is already running this file (runtime exists) or when imported by tests.
if __name__ == "__main__" and Path(sys.argv[0]).name == "app.py":
    from streamlit.runtime import exists as _st_running
    if not _st_running():
        from streamlit.web import cli as _stcli
        _cred = Path.home() / ".streamlit" / "credentials.toml"      # avoids Streamlit's first-run email prompt blocking the start
        if not _cred.exists():
            _cred.parent.mkdir(exist_ok=True)
            _cred.write_text('[general]\nemail = ""\n', encoding="utf-8")
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.headless=false", "--browser.gatherUsageStats=false"]
        sys.exit(_stcli.main())


import html
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src import config as C
from src import location_service as L
from src import organic_guidance as og
from src import soil_service as S
from src import weather_service as W
from src.data_preprocessing import InputValidationError
from src.explainability import build_explainer, explain_prediction
from src.i18n import LANGS, t, translate_kb
from src.reference_check import check_crop
from src.ui_simple import render as render_simple
from src.prediction import RecommenderSet, ModelNotAvailableError
from src.ui_terrace import render_terrace_guide, render_terrace_screen
from src.ui_garden import render_garden_screen
from src.ranking import LAND_SLOPES, FarmerProfile, RankingConfigError, area_to_hectares, load_crop_traits, load_weights, rank_candidates
from mlops.serving.client import call_mlops_predict

load_dotenv(C.PROJECT_ROOT / ".env")
SS = st.session_state
if SS.get("_pending_lang") in ("en", "kn", "hi"):          # a spoken "Kannada/Hindi/English" command: applied before the language widget exists
    SS["lang_sel"] = SS.pop("_pending_lang")
LANG = SS.get("lang_sel", "en")


def T(key: str, **kw) -> str:
    return t(key, LANG, **kw)


st.set_page_config(page_title=T("app.page_title"), page_icon="🌾", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(135deg,#1b5e20 0%,#43a047 60%,#9ccc65 100%);color:#fff;padding:1.3rem 1.6rem;border-radius:18px;margin-bottom:.8rem}
.hero .t{font-size:1.6rem;font-weight:800;line-height:1.25}.hero .s{opacity:.95;margin-top:.35rem;font-size:1rem}
.steps{display:flex;gap:.5rem;flex-wrap:wrap;margin:.2rem 0 .6rem}
.step{background:rgba(46,125,50,.12);border:1px solid rgba(46,125,50,.4);padding:.25rem .85rem;border-radius:999px;font-size:.85rem}
.sec{display:flex;align-items:center;gap:.6rem;font-size:1.3rem;font-weight:700;margin:1.5rem 0 .5rem;border-left:6px solid #43a047;padding-left:.7rem}
.sec .n{background:#2e7d32;color:#fff;border-radius:50%;min-width:1.9rem;height:1.9rem;display:inline-flex;align-items:center;justify-content:center;font-size:1rem}
.card{border:1px solid rgba(46,125,50,.35);border-radius:18px;padding:1rem 1.2rem;background:rgba(46,125,50,.07)}
.card.first{border:2px solid #2e7d32;background:rgba(46,125,50,.15)}
.card .rk{display:inline-block;background:#2e7d32;color:#fff;border-radius:999px;padding:.1rem .7rem;font-size:.85rem;font-weight:700}
.card .cn{font-size:1.7rem;font-weight:800;margin:.4rem 0}.card .pr{font-size:2rem;font-weight:800;color:#2e7d32;line-height:1.1}
.card .lb{font-size:.8rem;opacity:.75;margin-bottom:.4rem}
.bar{height:9px;border-radius:6px;background:rgba(0,0,0,.12);overflow:hidden}.bar>div{height:100%;background:linear-gradient(90deg,#81c784,#2e7d32)}
.final{background:linear-gradient(135deg,#2e7d32,#66bb6a);color:#fff;border-radius:16px;padding:1rem 1.3rem;font-size:1.25rem;margin:.8rem 0}
</style>""", unsafe_allow_html=True)

CROP_EMOJI = {"rice": "🌾", "maize": "🌽", "chickpea": "🫘", "kidneybeans": "🫘", "pigeonpeas": "🌱", "mothbeans": "🌱", "mungbean": "🌱",
              "blackgram": "🫘", "lentil": "🫘", "pomegranate": "🔴", "banana": "🍌", "mango": "🥭", "grapes": "🍇", "watermelon": "🍉",
              "muskmelon": "🍈", "apple": "🍎", "orange": "🍊", "papaya": "🍈", "coconut": "🥥", "cotton": "☁️", "jute": "🌿", "coffee": "☕"}


def crop_name(c: str) -> str:
    return T(f"crop.{c}")


def sec(n: int, key: str, icon: str = ""):
    st.markdown(f'<div class="sec"><span class="n">{n}</span>{icon} {html.escape(T(key))}</div>', unsafe_allow_html=True)


for k, v in {"location": None, "geo_candidates": [], "temperature": None, "humidity": None, "rainfall": None, "ph_input": None,
             "src_temp": None, "src_rain": None, "src_ph": None, "soil_info": None, "result": None, "msg_weather": None,
             "msg_rain": None, "msg_soil": None, "msg_loc": None, "_loc_sig": None, "annual_rain": None}.items():
    SS.setdefault(k, v)


# ------------------------------------------------------------------ messages (stored language-neutral, rendered in LANG)
def err_key(exc: Exception) -> str:
    table = [(L.LocationNotFoundError, "err.location_not_found"), (L.GeocodingError, "err.geocoding"), (L.GPSUnavailableError, "err.gps"),
             (L.InvalidCoordinatesError, "err.coords"), (W.WeatherDataMissingError, "err.weather_missing"), (W.WeatherError, "err.weather"),
             (S.SoilDataUnavailableError, "err.soil_nodata"), (S.SoilInputError, "err.soil_input"), (S.SoilError, "err.soil_service"),
             (InputValidationError, "err.input")]
    return next((k for cls, k in table if isinstance(exc, cls)), "err.generic")


def set_msg(name: str, kind: str, keys: list[str], detail: str | None = None):
    SS[name] = (kind, keys, detail)


def show_msg(name: str, where=st):
    if SS[name]:
        kind, keys, detail = SS[name]
        text = " ".join(T(k) for k in keys)
        {"ok": where.success, "warn": where.warning}.get(kind, where.error)(text)
        if kind != "ok" and detail:
            where.caption(T("err.detail", detail=detail))


def src_text(d) -> str:
    if not d:
        return T("wx.notset")
    kind = d["kind"]
    if kind == "manual":
        return T("src.manual")
    if kind == "soilgrids":
        return T("src.soilgrids")
    if kind == "owm":
        return T("src.owm", time=d["time"])
    if kind == "om":
        return T("src.om", time=d["time"])
    w = d["window"]
    return T("src.rain", window=T(f"season.{w}") if w in C.SEASONS else T("wx.whole_year"), y0=d["y0"], y1=d["y1"], used=d["used"], exp=d["exp"])


# --------------------------------------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner=False)
def load_recommender_set():
    return RecommenderSet.load()


@st.cache_resource(show_spinner=False)
def get_explainer(variant: str, _rec):
    return build_explainer(_rec.bundle)          # cached PER VARIANT (the _rec argument is not part of the cache key)


try:
    REC_SET = load_recommender_set()
    rec = REC_SET.full
except ModelNotAvailableError as exc:
    st.error(T("err.model")); st.caption(str(exc)); st.stop()
try:
    RANK_CFG, TRAITS = load_weights(), load_crop_traits()
except RankingConfigError as exc:
    st.error(T("err.config")); st.caption(str(exc)); st.stop()
meta, rng = rec.metadata, rec.training_ranges


# ---------------------------------------------------------------------------------------------------------- callbacks
def cb_fetch_weather():
    loc = SS.location
    if not loc:
        set_msg("msg_weather", "error", ["wx.set_loc_first"]); return
    try:
        w, _ = W.get_current_weather_auto(loc.latitude, loc.longitude, api_key=SS.get("owm_key"))
        SS.temperature, SS.humidity = round(w.temperature_c, 1), round(w.humidity_pct, 1)
        kind = "owm" if w.source.startswith("OpenWeatherMap") else "om"
        SS.src_temp = {"kind": kind, "time": w.observed_at_utc or "-"}
        extra = []
        if kind == "om":
            extra = ["note.owm_failed"] if (SS.get("owm_key") or os.environ.get(W.API_KEY_ENV)) else ["note.no_owm_key"]
        set_msg("msg_weather", "ok", ["note.weather_instant"] + extra)
    except (W.WeatherError, L.LocationError) as exc:
        set_msg("msg_weather", "error", [err_key(exc)], str(exc))


def cb_fetch_rain(window_choice: str, season: str):
    loc = SS.location
    if not loc:
        set_msg("msg_rain", "error", ["wx.set_loc_first"]); return
    window = season if window_choice == "season" else "year"
    try:
        r = W.get_rainfall_climatology(loc.latitude, loc.longitude, W.months_for(window))
        SS.rainfall = r.mean_monthly_mm
        if r.annual_total_mm is not None:
            SS.annual_rain = r.annual_total_mm
        SS.src_rain = {"kind": "rain", "window": window, "y0": r.years[0], "y1": r.years[1], "used": r.month_samples_used, "exp": r.month_samples_expected}
        set_msg("msg_rain", "ok", ["note.rainfall_convention"])
    except (W.WeatherError, L.LocationError) as exc:
        set_msg("msg_rain", "error", ["err.rain"], str(exc))


def cb_fetch_soil(fast: bool = False):
    loc = SS.location
    if not loc:
        set_msg("msg_soil", "error", ["wx.set_loc_first"]); return
    key = (round(loc.latitude, 3), round(loc.longitude, 3))
    cache = SS.setdefault("_soil_cache", {})
    try:
        info = cache.get(key) or S.get_soilgrids_info(loc.latitude, loc.longitude, timeout=20 if fast else 45, attempts=1 if fast else 2)
        cache[key] = info                                    # remember per location: avoids repeat calls to a rate-limited service
        SS.soil_info = info
        if info.ph is not None:
            SS.ph_input, SS.src_ph = info.ph, {"kind": "soilgrids"}
        set_msg("msg_soil", "ok", ["soil.ph_filled", "soil.p_k_note"])
    except (S.SoilError, L.LocationError) as exc:
        SS.soil_info = None
        soft = isinstance(exc, (S.SoilServiceError, S.SoilDataUnavailableError))
        set_msg("msg_soil", "warn" if soft else "error", [err_key(exc)], str(exc))


def cb_fetch_all():
    cb_fetch_weather()
    cb_fetch_rain(SS.get("rain_window", "season"), SS.get("season_sel", "kharif"))
    if SS.get("soil_mode_sel", "manual") == "auto":
        cb_fetch_soil(fast=True)                             # short wait here; the dedicated soil button waits longer


def cb_manual(which: str):
    SS[{"temp": "src_temp", "rain": "src_rain", "ph": "src_ph"}[which]] = {"kind": "manual"}


# ------------------------------------------------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.radio(T("lang.label"), list(LANGS), format_func=LANGS.get, key="lang_sel", horizontal=True)
sb.title("🌾 " + T("sidebar.title"))
sb.caption(T("sidebar.region"))

sb.radio(T("s.mode_label"), ["simple", "terrace", "garden", "detailed"], format_func=lambda m: T(f"s.mode_{m}"), key="ui_mode")
if SS.get("ui_mode", "simple") == "simple":
    # Simple farmer screen (default): 3 questions -> best crops. The detailed screen below stays available for students/experts.
    render_simple(T, LANG, REC_SET, TRAITS, RANK_CFG, meta, crop_name, CROP_EMOJI)
    st.stop()
if SS.get("ui_mode") == "terrace":
    # Terrace farming screen: a SIMPLE level for farmers and a DETAILED level for students / experts.
    render_terrace_screen(T, LANG, TRAITS, RANK_CFG, crop_name, CROP_EMOJI)
    st.stop()
if SS.get("ui_mode") == "garden":
    # Terrace GARDENING (roof / balcony): a SIMPLE level for home gardeners and farmers and a DETAILED level for students / experts.
    render_garden_screen(T, LANG)
    st.stop()

sb.subheader(T("sb.location"))
method = sb.radio(T("loc.method"), ["gps", "latlon", "name"], format_func=lambda m: T(f"loc.m_{m}"), key="loc_method")
if method == "gps":
    try:
        from streamlit_geolocation import streamlit_geolocation
        with sb:
            st.caption(T("loc.gps_hint"))
            gps = streamlit_geolocation()
        if gps and gps.get("latitude") is not None:
            try:
                SS.location = L.parse_gps_result(gps); SS.msg_loc = None
            except L.LocationError as exc:
                set_msg("msg_loc", "error", [err_key(exc)], str(exc))
        elif SS.location is None:
            set_msg("msg_loc", "error", ["err.gps"])
    except Exception as exc:
        set_msg("msg_loc", "error", ["err.gps"], f"{type(exc).__name__}")
elif method == "latlon":
    lat = sb.number_input(T("loc.lat"), value=None, format="%.5f", placeholder=T("loc.lat_ph"), key="lat_in")
    lon = sb.number_input(T("loc.lon"), value=None, format="%.5f", placeholder=T("loc.lon_ph"), key="lon_in")
    if sb.button(T("loc.use_coords"), key="btn_coords"):
        try:
            SS.location = L.from_manual_coordinates(lat, lon); SS.msg_loc = None
        except L.LocationError as exc:
            set_msg("msg_loc", "error", [err_key(exc)], str(exc))
else:
    q = sb.text_input(T("loc.name_input"), placeholder=T("loc.name_ph"), key="place_q")
    india_only = sb.checkbox(T("loc.india_only"), value=True, key="india_only")
    if sb.button(T("loc.search"), key="btn_search"):
        try:
            SS.geo_candidates = L.geocode(q, restrict_to_india=india_only); SS.msg_loc = None
        except L.LocationError as exc:
            SS.geo_candidates = []; set_msg("msg_loc", "error", [err_key(exc)], str(exc))
    if SS.geo_candidates:
        labels = [f"{c.label}  ({c.latitude:.3f}, {c.longitude:.3f})" for c in SS.geo_candidates]
        pick = sb.selectbox(T("loc.matches"), range(len(labels)), format_func=lambda i: labels[i], key="place_pick")
        if sb.button(T("loc.use_place"), key="btn_place"):
            SS.location = SS.geo_candidates[pick]; SS.msg_loc = None
if SS.location is None:
    show_msg("msg_loc", sb)

with sb.expander(T("key.expander")):
    st.text_input(T("key.label"), type="password", key="owm_key", help=T("key.help"))
sig = (SS.location.latitude, SS.location.longitude) if SS.location else None
if SS._loc_sig != sig:                      # location changed -> drop stale messages / soil info
    SS._loc_sig = sig
    for k in ("msg_weather", "msg_rain", "msg_soil"):
        SS[k] = None
    SS.soil_info = None

sb.subheader(T("sb.soil"))
soil_mode = sb.radio(T("soil.mode"), ["manual", "auto"], format_func=lambda m: T(f"soil.mode_{m}"), key="soil_mode_sel")
sb.caption(T("note.npk"))
n_in = sb.number_input(T("feature.N"), value=None, min_value=0.0, placeholder=T("ph.range", lo=f"{rng['N']['min']:g}", hi=f"{rng['N']['max']:g}"), key="n_in")
p_in = sb.number_input(T("feature.P"), value=None, min_value=0.0, placeholder=T("ph.range", lo=f"{rng['P']['min']:g}", hi=f"{rng['P']['max']:g}"), key="p_in")
k_in = sb.number_input(T("feature.K"), value=None, min_value=0.0, placeholder=T("ph.range", lo=f"{rng['K']['min']:g}", hi=f"{rng['K']['max']:g}"), key="k_in")
sb.number_input(T("feature.ph"), value=None, min_value=0.0, max_value=14.0, format="%.2f", key="ph_input",
                placeholder=T("ph.range", lo=f"{rng['ph']['min']:.1f}", hi=f"{rng['ph']['max']:.1f}"), on_change=cb_manual, args=("ph",))

sb.subheader(T("sb.farm"))
area = sb.number_input(T("farm.area"), min_value=0.01, value=1.0, step=0.5, key="area_in")
area_unit = sb.selectbox(T("farm.unit"), ["hectare", "acre"], format_func=lambda u: T(f"unit.{u}"), key="unit_in")
water = sb.selectbox(T("farm.water"), ["low", "medium", "high"], format_func=lambda w: T(f"water.{w}"), key="water_in")
land_slope = sb.selectbox(T("farm.slope"), list(LAND_SLOPES), format_func=lambda x: T(f"land.{x}"), key="land_slope_in")
season = sb.selectbox(T("farm.season"), C.SEASONS, format_func=lambda s: T(f"season.{s}"), key="season_sel")
crop_opts = sorted(TRAITS, key=crop_name)
my_crop = sb.selectbox(T("farm.my_crop"), [""] + crop_opts, format_func=lambda c: T("farm.no_crop") if c == "" else crop_name(c), key="my_crop")
pref_crops = sb.multiselect(T("farm.pref_crops"), crop_opts, format_func=crop_name, key="pref_crops")
cats = sorted({t_["category"] for t_ in TRAITS.values()})
pref_cats = sb.multiselect(T("farm.pref_cats"), cats, format_func=lambda c: T(f"cat.{c}"), key="pref_cats")
area_ha = area_to_hectares(area, area_unit)
farmer_now = FarmerProfile(area_ha, water, season, list(pref_crops), list(pref_cats), land_slope)
asked_crops = list(dict.fromkeys(([my_crop] if my_crop else []) + list(pref_crops)))      # every crop the farmer named, once, in order

# ------------------------------------------------------------------------------------------------------------- hero
st.markdown(f'<div class="hero"><div class="t">🌾 {html.escape(T("app.title"))}</div><div class="s">{html.escape(T("app.subtitle"))}</div></div>', unsafe_allow_html=True)
st.markdown('<div class="steps">' + "".join(f'<span class="step">{i}. {html.escape(T(k))}</span>' for i, k in
            enumerate(["step.location", "step.weather", "step.soil", "step.farm", "step.result"], 1)) + "</div>", unsafe_allow_html=True)
st.caption(T("app.caption"))

# 1 Location
sec(1, "sec.location", "📍")
loc = SS.location
if loc:
    st.markdown(f"**{html.escape(loc.label)}**  \n" + T("loc.shown", lat=f"{loc.latitude:.5f}", lon=f"{loc.longitude:.5f}", source=T(f"loc.src.{loc.source}")))
    if loc.region_notice():
        st.warning(T("loc.outside_india"))
else:
    st.info(T("loc.none"))

# 2 Weather
sec(2, "sec.weather", "⛅")
st.button(T("wx.fetch_all"), on_click=cb_fetch_all, disabled=loc is None, help=T("wx.fetch_all_help"), type="primary")
w1, w2 = st.columns(2)
with w1:
    st.button(T("wx.fetch"), on_click=cb_fetch_weather, disabled=loc is None)
    show_msg("msg_weather")
with w2:
    rain_window = st.radio(T("wx.rain_window"), ["season", "year"], format_func=lambda w: T(f"wx.win_{w}"), horizontal=True, key="rain_window")
    st.button(T("wx.fetch_rain"), on_click=cb_fetch_rain, args=(rain_window, season), disabled=loc is None)
    show_msg("msg_rain")
t1, t2, t3 = st.columns(3)
t1.number_input(T("feature.temperature"), value=None, format="%.1f", key="temperature", on_change=cb_manual, args=("temp",))
t2.number_input(T("feature.humidity"), value=None, format="%.1f", key="humidity", on_change=cb_manual, args=("temp",))
t3.number_input(T("feature.rainfall"), value=None, format="%.1f", key="rainfall", on_change=cb_manual, args=("rain",))
st.number_input(T("feature.annual_rain"), value=None, format="%.0f", key="annual_rain", help=T("wx.annual_note"))
st.caption(T("wx.sources", t=src_text(SS.src_temp), r=src_text(SS.src_rain)))
with st.expander(T("wx.about")):
    st.write(T("note.rainfall_convention")); st.write(T("note.weather_instant_long")); st.write(T("wx.no_random"))

# 3 Soil
sec(3, "sec.soil", "🌱")
st.button(T("soil.get_ph"), on_click=cb_fetch_soil, disabled=not (loc and soil_mode == "auto"))
show_msg("msg_soil")
si = SS.soil_info
if si:
    st.caption(T("soil.source_line", source=si.source, depth=T("soil.depth")))
    if si.ph is not None:
        st.write(T("soil.ph_modelled", v=si.ph))
    if si.nitrogen_total is not None:
        st.write(T("soil.n_context", v=si.nitrogen_total, u=si.nitrogen_units)); st.caption(T("soil.n_note"))
    st.caption(si.citation)
if SS.src_ph:
    st.caption(T("soil.ph_source", s=src_text(SS.src_ph)))

# 4 Farmer
sec(4, "sec.farmer", "👨‍🌾")
area_ha = area_to_hectares(area, area_unit)
st.markdown(T("farm.summary", area=f"{area:g}", unit=T(f"unit.{area_unit}"), ha=f"{area_ha:.2f}", water=T(f"water.{water}"), season=T(f"season.{season}"),
              crops=", ".join(crop_name(c) for c in pref_crops) or T("farm.none"), cats=", ".join(T(f"cat.{c}") for c in pref_cats) or T("farm.none")))

# ------------------------------------------------------------------------------------------------ compute
need = [T(f"feature.short.{f}") for f, ok in [("temperature", SS.temperature is not None), ("humidity", SS.humidity is not None),
                                                ("rainfall", SS.rainfall is not None)] if not ok]
if need:
    st.info(T("chk.need", items=", ".join(need)))
else:
    st.success(T("chk.ready"))
if None in (n_in, p_in, k_in, SS.ph_input):
    st.caption(T("chk.soil_optional"))
if st.button(T("btn.recommend"), type="primary", disabled=bool(need)):
    try:
        ph_val = SS.ph_input
        if ph_val is None and soil_mode == "auto" and SS.soil_info is not None:
            ph_val = SS.soil_info.ph
        values = {"temperature": SS.temperature, "humidity": SS.humidity, "rainfall": SS.rainfall,       # weather: required
                  "N": n_in, "P": p_in, "K": k_in, "ph": ph_val}                                          # soil: optional
        res = REC_SET.recommend(values)                    # picks the richest model the given inputs allow
        api_res = call_mlops_predict(values)               # optional FastAPI service with retry & local fallback
        if api_res and api_res.get("top_k"):
            res["mlops_api"] = {"model_version": api_res.get("model_version"), "run_id": api_res.get("run_id"),
                                "fallback_used": api_res.get("fallback_used"), "latency_ms": api_res.get("latency_ms")}
        res["ranking"] = rank_candidates(res["top_k"], farmer_now, TRAITS, RANK_CFG)
        res["values"] = values
        SS.result = res
    except (InputValidationError, ValueError) as exc:
        SS.result = None
        st.error(T("err.fix_inputs")); st.caption(T("err.detail", detail=str(exc)))

res = SS.result
if res:
    st.divider()
    for w in res["warnings"]:
        st.warning(w)
    # 5 Top-3
    _n = iter(range(5, 30))
    sec(next(_n), "sec.top3", "🏆")
    cols = st.columns(3)
    for col, tk in zip(cols, res["top_k"]):
        pct = max(2.0, tk["probability"] * 100)
        col.markdown(f'<div class="card {"first" if tk["rank"] == 1 else ""}"><span class="rk">{html.escape(T("res.rank", n=tk["rank"]))}</span>'
                     f'<div class="cn">{CROP_EMOJI.get(tk["crop"], "🌱")} {html.escape(crop_name(tk["crop"]))}</div>'
                     f'<div class="pr">{html.escape(tk["probability_text"])}</div><div class="lb">{html.escape(T("res.prob"))}</div>'
                     f'<div class="bar"><div style="width:{pct:.1f}%"></div></div></div>', unsafe_allow_html=True)
    st.caption("🧭 " + T(f"mode.{res['variant']}"))
    if res["variant"] != "full":
        mm = res["mode_metrics"]
        st.warning(T("mode.note.reduced", used=", ".join(T(f"feature.short.{f}") for f in res["features"]),
                     top1=f"{mm['top1']:.3f}", top3=f"{mm['top3']:.3f}", n=mm["n_test"]))
    if res.get("ignored"):
        st.caption(T("mode.ignored", items=", ".join(T(f"feature.short.{f}") for f in res["ignored"])))
    st.info(T("note.probability"))
    st.caption(T("res.model_line", model=res["model"], cal=res["calibration"]))
    if res["top_k"][0]["probability"] > 0.99 and res["top_k"][1]["probability"] < 0.01:
        st.caption(T("res.peaked"))

    def fao_text(item):
        if item["status"] == "na":
            return T("ref.status.na")
        return T("ref.value_fmt", status=T(f"ref.status.{item['status']}"), value=f"{item['value']:g}", omin=f"{item['optimal'][0]:g}", omax=f"{item['optimal'][1]:g}",
                 amin=f"{item['possible'][0]:g}", amax=f"{item['possible'][1]:g}")

    def fao_for(crop):
        return check_crop(crop, temperature_c=res["values"].get("temperature"), annual_rainfall_mm=SS.annual_rain, ph=res["values"].get("ph"))
    with st.expander("🧪 " + T("ref.title")):
        st.caption(T("ref.caption"))
        fao_rows = []
        for tk in res["top_k"]:
            fc = fao_for(tk["crop"])
            if fc:
                by = {i["factor"]: i for i in fc["items"]}
                fao_rows.append({T("ref.col_crop"): crop_name(tk["crop"]), T("ref.col_temp"): fao_text(by["temperature_c"]),
                                 T("ref.col_rain"): fao_text(by["annual_rainfall_mm"]), T("ref.col_ph"): fao_text(by["ph"])})
        st.dataframe(pd.DataFrame(fao_rows), hide_index=True, width="stretch")
        if SS.annual_rain is None:
            st.caption(T("ref.no_annual"))

    # 6 Ranking
    sec(next(_n), "sec.ranking", "⚖️")
    st.caption(T("rk.caption"))
    rk = res["ranking"]
    prob_text = {tk["crop"]: tk["probability_text"] for tk in res["top_k"]}
    st.dataframe(pd.DataFrame([{T("rk.col_final"): r["final_rank"], T("rk.col_crop"): crop_name(r["crop"]), T("rk.col_score"): round(r["farmer_fit_score"], 3),
                                T("rk.col_ml_rank"): r["ml_rank"], T("rk.col_ml_prob"): prob_text[r["crop"]]} for r in rk]), hide_index=True, width="stretch")
    if any(r["changed_vs_ml"] for r in rk):
        st.write(T("rk.changed"))

    def why(comp):
        rs, p = comp["reason"], dict(comp["reason"]["params"])
        for k in ("need", "have"):
            if k in p:
                p[k] = T(f"lvl.{p[k]}")
        if "season" in p:
            p["season"] = T(f"season.{p['season']}")
        if "cat" in p:
            p["cat"] = T(f"cat.{p['cat']}")
        if "land" in p:
            p["land"] = T(f"landname.{p['land']}")
        return T(f"why.{rs['key']}", **p)
    with st.expander(T("rk.how")):
        for r in rk:
            st.markdown(f"**{crop_name(r['crop'])}**")
            st.dataframe(pd.DataFrame([{T("rk.comp"): T(f"comp.{k}"), T("rk.score"): round(v["score"], 2), T("rk.weight"): round(v["weight"], 2), T("rk.why"): why(v)}
                                       for k, v in r["components"].items()]), hide_index=True, width="stretch")
    final_crop = rk[0]["crop"]
    st.markdown(f'<div class="final">🌾 {T("rk.final", crop="<b>" + html.escape(crop_name(final_crop)) + "</b>")}</div>', unsafe_allow_html=True)

    # crop-order helper: crops the farmer named first, then the model's picks, then everything else (so ANY crop can be inspected)
    crops = [tk["crop"] for tk in res["top_k"]]
    crop_order = list(dict.fromkeys(list(asked_crops) + [final_crop] + crops + crop_opts))
    state_key = f"{final_crop}_{my_crop}_{'-'.join(pref_crops)}"

    if asked_crops:
        sec(next(_n), "sec.asked", "🎯")
        total = len(res["all_ranked"])
        for crop in asked_crops:
            ml = next(x for x in res["all_ranked"] if x["crop"] == crop)
            with st.container(border=True):
                st.markdown(f"### {CROP_EMOJI.get(crop, '🌱')} " + T("ask.rank_line", crop=crop_name(crop), rank=ml["rank"], total=total, prob=ml["probability_text"]))
                st.write(T("ask.in_top3") if ml["rank"] <= 3 else T("ask.not_top3", rank=ml["rank"], total=total, prob=ml["probability_text"]))
                fit = rank_candidates([{"crop": crop, "probability": ml["probability"], "rank": ml["rank"]}], farmer_now, TRAITS, RANK_CFG)[0]
                st.markdown(T("ask.fit", score=f"{fit['farmer_fit_score']:.3f}"))
                with st.expander(T("rk.how")):
                    st.dataframe(pd.DataFrame([{T("rk.comp"): T(f"comp.{k}"), T("rk.score"): round(v["score"], 2), T("rk.weight"): round(v["weight"], 2), T("rk.why"): why(v)}
                                               for k, v in fit["components"].items()]), hide_index=True, width="stretch")
                st.markdown(f"**{T('ask.evidence')}**")
                fc = fao_for(crop)
                if fc:
                    bad = [i for i in fc["items"] if i["status"] in ("below_possible", "above_possible")]
                    if bad:
                        st.write("• " + T("ask.fao_outside", items="; ".join(f"{T('ref.f.' + i['factor'])} {i['value']:g} ({T('ref.status.' + i['status'])})" for i in bad)))
                    else:
                        st.write("• " + T("ask.fao_ok"))
                    if any(i["status"] == "na" for i in fc["items"]):
                        st.caption(T("ask.fao_na"))
                ctx = og.condition_context(crop, res["values"], meta.get("crop_feature_profiles_training_split"))["items"]
                odd = [it for it in ctx if it["status"] != "within typical"]
                if odd:
                    st.write("• " + T("ask.typical_out", items="; ".join(f"{T('factor.' + it['factor'])} {it['value']:g} ({T('status.' + it['status'])}, {it['typical_range_p25_p75'][0]}-{it['typical_range_p25_p75'][1]})" for it in odd)))
                    for it in odd:
                        if it["advice"]:
                            st.write("   → " + translate_kb(it["advice"], LANG))
                else:
                    st.write("• " + T("ask.typical_ok"))
                st.caption(T("ask.pointer"))

    # 7 SHAP
    sec(next(_n), "sec.shap", "🔍")
    shap_crop = st.selectbox(T("shap.explain_for"), crop_order, format_func=crop_name, key=f"shap_crop_{state_key}")
    with st.spinner(T("shap.spinner")):
        ex = explain_prediction(res["rec"].bundle, res["input"], [shap_crop], get_explainer(res["variant"], res["rec"]))[shap_crop]
    st.subheader(T("shap.factors"))
    for c in ex["contributions"][:4]:
        if c["direction"] != "neutral":
            key = "shap.supports" if c["direction"] == "supports" else "shap.against"
            st.write("• " + T(key, label=T(f"feature.{c['feature']}"), value=f"{c['input_value']:g}", crop=crop_name(shap_crop), strength=T(f"shap.{c['strength']}")))
    chart_df = pd.DataFrame([{"label": f"{T('feature.short.' + c['feature'])} = {c['input_value']:g}", "shap": c["shap_value"]} for c in ex["contributions"]])
    st.caption(T("shap.chart_title", crop=crop_name(shap_crop)))
    st.altair_chart(alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("shap:Q", title=T("shap.chart_x")), y=alt.Y("label:N", sort="-x", title=None),
        color=alt.condition(alt.datum.shap > 0, alt.value("#2e7d32"), alt.value("#c62828")), tooltip=["label", "shap"]), width="stretch")
    with st.expander(T("shap.technical")):
        st.write(T("shap.def"))
        st.write(T("shap.explained", model=res["model"], space=ex["output_space"], base=f"{ex['expected_value']:.4f}"))
        st.caption(T("shap.strength_note"))
        st.dataframe(pd.DataFrame([{T("shap.col_feature"): T(f"feature.{c['feature']}"), T("shap.col_value"): c["input_value"], T("shap.col_shap"): round(c["shap_value"], 4),
                                    T("shap.col_dir"): T(f"dir.{c['direction']}"), T("shap.col_strength"): T(f"shap.{c['strength']}")} for c in ex["contributions"]]), hide_index=True)
        gcsv = C.SHAP_DIR / "mean_abs_shap_overall.csv"
        if gcsv.exists():
            gdf = pd.read_csv(gcsv, index_col=0).iloc[:, 0]
            st.caption(T("shap.global"))
            st.bar_chart(pd.DataFrame({T("shap.col_shap"): {T(f"feature.short.{f}"): v for f, v in gdf.items()}}))

    # 8 Guidance
    sec(next(_n), "sec.guidance", "📘")
    st.caption(T("gd.caption"))
    og_crop = st.selectbox(T("gd.show_for"), crop_order, format_func=crop_name, key=f"og_crop_{state_key}")
    g = og.build_guidance(og_crop, res["values"], meta.get("crop_feature_profiles_training_split"))
    cg = translate_kb(g["crop_guidance"] or {}, LANG)
    t_pr, t_fe, t_we, t_so, t_te = st.tabs([T("tab.practices"), T("tab.fert"), T("tab.weather"), T("tab.soil"), T("t.tab")])
    with t_pr:
        for k in ("soil_preparation", "nutrient_management", "rotation_or_intercropping", "water_management", "weed_management", "pest_disease_management", "notes"):
            if cg.get(k):
                st.markdown(f"**{T('prac.' + k)}.** {cg[k]}")
        with st.expander(T("gd.general")):
            for name, p in translate_kb(og.get_practices(), LANG).items():
                st.markdown(f"**{T('prac.' + name)}** - {p['summary']}")
                for pt in p["key_points"]:
                    st.write("• " + pt)
                for pr in p["precautions"]:
                    st.write("⚠ " + pr)
    with t_fe:
        fg = cg.get("fertilizer_guidance")
        if fg:
            o, cv_ = st.columns(2)
            o.markdown(f"**🌿 {T('gd.org_for', crop=crop_name(og_crop))}**\n" + "\n".join(f"- {x}" for x in fg["organic"]))
            cv_.markdown(f"**🧪 {T('gd.conv_for', crop=crop_name(og_crop))}**\n" + "\n".join(f"- {x}" for x in fg["conventional"]))
            st.caption(fg["note"])
        with st.expander(T("gd.gloss")):
            gl = translate_kb(og.get_conventional_glossary(), LANG)
            for it in gl["items"]:
                st.write(f"**{it['name']}** - {it['role']}")
            st.caption(gl["disclaimer"] + " " + gl["inm_note"])
    with t_we:
        cc = g["condition_context"]
        st.markdown(f"**{T('gd.wx_compare')}**"); st.caption(T("gd.wx_compare_cap"))
        any_adv = False
        for it in cc.get("items", []):
            st.write("• " + T("gd.value_line", factor=T(f"factor.{it['factor']}"), value=f"{it['value']:g}", status=T(f"status.{it['status']}"),
                              lo=it["typical_range_p25_p75"][0], hi=it["typical_range_p25_p75"][1]))
            if it["advice"]:
                any_adv = True; st.write("   → " + translate_kb(it["advice"], LANG))
        if cc.get("items") and not any_adv:
            st.write(T("gd.no_unusual"))
        st.markdown(f"**{T('gd.if_weather', crop=crop_name(og_crop))}**")
        wa = cg.get("weather_condition_advice", {})
        for key in ("heavy_rainfall", "low_rainfall", "high_temperature", "high_humidity"):
            if wa.get(key):
                with st.expander(T(f"wxk.{key}"), expanded=(key == "heavy_rainfall")):
                    st.write(wa[key])
    with t_so:
        if g["ph"]:
            ph = translate_kb(g["ph"], LANG)
            st.markdown(T("gd.ph_line", ph=f"{g['ph']['ph']:g}", label=ph["label"], note=ph["note"]))
        nc = translate_kb(g["nutrient_context"], LANG)
        if nc.get("items"):
            st.markdown(f"**{T('gd.nutrients')}**"); st.caption(nc["intro"])
            for it in nc["items"]:
                tips = "; ".join(it["related_practices"]) if it["related_practices"] else T("gd.no_action")
                st.write("• " + T("gd.nutr_line", n=T(f"feature.short.{it['nutrient']}"), v=f"{it['value']:g}", status=T(f"status.{it['status']}"),
                                  lo=it["typical_range_p25_p75"][0], hi=it["typical_range_p25_p75"][1], tips=tips))
        if not g["ph"] and not nc.get("items"):
            st.info(T("gd.no_soil"))
    with t_te:
        render_terrace_guide(T, LANG, land_slope, [og_crop], TRAITS, crop_name, as_expander=False)
    st.caption(translate_kb(g["disclaimer"], LANG))

    # 9 Fertilizer how-to
    sec(next(_n), "sec.fertilizer", "🧑‍🌾")
    methods = translate_kb(og.get_fertilizer_methods(), LANG)
    for tab, m in zip(st.tabs([m["title"] for m in methods.values()]), methods.values()):
        with tab:
            for key in ("materials", "preparation", "precautions", "advantages", "limitations"):
                st.markdown(f"**{T('lab.' + key)}**")
                for item in m[key]:
                    st.write("• " + item)
            st.markdown(f"**{T('lab.general_use')}.** {m['general_use']}")
    st.caption(T("fz.caption"))

    # 10 Compare
    sec(next(_n), "sec.compare", "⚖️")
    cmp_ = translate_kb(og.get_comparison(), LANG)
    st.dataframe(pd.DataFrame([{T("cmp.col_aspect"): r["aspect"], T("cmp.col_organic"): r["organic"], T("cmp.col_conv"): r["conventional"]} for r in cmp_["rows"]]),
                 hide_index=True, width="stretch")
    al = translate_kb(og.get_advantages_limitations(), LANG)
    a, b = st.columns(2)
    a.markdown(f"**{T('cmp.adv')}**\n" + "\n".join(f"- {x}" for x in al["advantages"]))
    b.markdown(f"**{T('cmp.lim')}**\n" + "\n".join(f"- {x}" for x in al["limitations"]))
    st.caption(cmp_["disclaimer"])

with st.expander(T("tech.expander")):
    ds, ts = meta["dataset"], meta["test_results"].get(meta["selected_model"], {})
    mode = T("tech.mode_manual_override") if meta.get("selection_mode") == "manual_override" else T("tech.mode_rule")
    st.write(T("tech.selected", model=meta["selected_model"], mode=mode, cal=meta["calibration"]["selected_method"]))
    st.write(T("tech.dataset", prov=ds["provenance"], rows=ds["rows_after_cleaning"], classes=ds["n_classes"], n_test=meta["split"]["n_test"], when=meta["trained_at_utc"]))
    if ts:
        st.write(T("tech.test", acc=f"{ts['accuracy']:.4f}", f1=f"{ts['f1_macro']:.4f}", top3=f"{ts['top3_accuracy']:.4f}"))
    st.write(T("tech.reference"))
    _dv = C.METRICS_DIR / "dataset_vs_fao_ecocrop.json"
    if _dv.exists():
        import json as _json
        d = _json.loads(_dv.read_text(encoding="utf-8"))
        gaps = "; ".join(f"{crop_name(c)} ({', '.join(T('ref.f.' + k) + ' ' + str(round(v * 100)) + '%' for k, v in g.items())})" for c, g in d["largest_gaps"]["possible_range_lt_0.9"].items())
        pct = lambda x: round(x * 100)
        st.write(T("tech.dataset_check", n=d["n_crops"], t=pct(d["mean_share_in_possible_range"]["temperature_c"]), p=pct(d["mean_share_in_possible_range"]["ph"]),
                   r=pct(d["mean_share_in_possible_range"]["annual_rainfall_mm"]), ra=pct(d["rainfall_read_as_annual_share_in_possible"]), gaps=gaps))
    st.markdown(f"**{T('tech.variants')}**")
    rows = []
    for vname, vrec in REC_SET.models.items():
        vm = vrec.metadata
        sel = vm["test_results_selected_calibrated"][vm["calibration"]["selected_method"]]
        rows.append({T("tech.col_mode"): T(f"mode.{vname}"), T("tech.col_inputs"): ", ".join(T(f"feature.short.{f}") for f in vrec.features),
                     T("tech.col_top1"): f"{sel['accuracy']:.4f}", T("tech.col_top3"): f"{sel['top3_accuracy']:.4f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.write(T("note.npk")); st.write(T("tech.limits")); st.caption(T("tr.review"))
