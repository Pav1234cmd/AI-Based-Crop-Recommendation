"""SIMPLE farmer screen: 3 questions -> best crops. No jargon, no charts, no probabilities.

    1. Where is your farm?  (village/town name or phone location)
    2. About your farm      (season, water, land size, optional crop in mind)
    3. Soil test            (optional)
    ->  Top 3 crops with best sowing months, water need, a plain 'do the checks agree?' tag, and what to do (fertilizers + weather tips).
All text goes through the translator (English / Kannada / Hindi). The detailed screen (src/ui_* in app.py) keeps the technical outputs.
"""
from __future__ import annotations

import html

import streamlit as st

from . import config as C
from . import location_service as L
from . import organic_guidance as og
from . import voice, voice_intents as VI
from .data_preprocessing import InputValidationError
from .i18n import LANGS, translate_kb
from .ranking import LAND_SLOPES, area_to_hectares
from .ui_terrace import render_terrace_guide
from .simple_flow import build_simple_result, default_season, get_weather_for_season
from .suitability import month_span
from .weather_service import WeatherError

SS = st.session_state
EXTRA_CSS = """<style>
.stars{font-size:1.35rem;color:#f9a825;letter-spacing:3px;line-height:1}
.tag{display:inline-block;font-size:.85rem;padding:.15rem .6rem;border-radius:999px;background:rgba(46,125,50,.12);margin-top:.35rem}
.sbig{font-size:1.05rem;margin:.2rem 0}
.bigh{font-size:1.5rem;font-weight:800;margin:1.2rem 0 .3rem;border-left:6px solid #43a047;padding-left:.6rem}
</style>"""


def month_text(T, months) -> str:
    parts = []
    for a, b in month_span(list(months)):
        parts.append(T(f"month.{a}") if a == b else T("s.span", a=T(f"month.{a}"), b=T(f"month.{b}")))
    return ", ".join(parts)


def _err_key(exc) -> str:
    from . import weather_service as W
    for cls, key in ((L.LocationNotFoundError, "err.location_not_found"), (L.GeocodingError, "err.geocoding"), (L.GPSUnavailableError, "err.gps"),
                     (L.InvalidCoordinatesError, "err.coords"), (W.WeatherError, "err.weather")):
        if isinstance(exc, cls):
            return key
    return "err.generic"


def _what_to_do(T, lang, crop):
    g = translate_kb(og.get_crop_guidance(crop) or {}, lang)
    fg, wa = g.get("fertilizer_guidance"), g.get("weather_condition_advice", {})
    if fg:
        a, b = st.columns(2)
        a.markdown(f"**{T('s.organic')}**\n" + "\n".join(f"- {x}" for x in fg["organic"]))
        b.markdown(f"**{T('s.normal')}**\n" + "\n".join(f"- {x}" for x in fg["conventional"]))
        st.caption(T("fz.caption"))
    for key, label in (("heavy_rainfall", "s.if_rain"), ("low_rainfall", "s.if_dry"), ("high_temperature", "s.if_hot")):
        if wa.get(key):
            st.markdown(f"**{T(label)}**  \n{wa[key]}")


def _slot_text(T, slot, val, crop_name) -> str:
    if slot == "season":
        return T(f"season.{val}")
    if slot == "water":
        return T(f"s.water_{val}")
    if slot == "land":
        return f"{val[0]:g} {T('unit.' + val[1])}"
    if slot == "crop":
        return crop_name(val)
    if slot == "slope":
        return T(f"landname.{val}")
    if slot == "language":
        return LANGS[val]
    return "✔"


def _handle_place_voice(ev):
    """A spoken place: offline gazetteer first, then the online geocoder; the best match is selected (the farmer can pick another)."""
    text = ev["text"]
    cands, _how = VI.voice_place_search(text, lambda q: L.geocode(q, restrict_to_india=True))
    SS["s_place"] = VI.clean_place(text) or text
    if cands:
        SS["s_cands"], SS["s_pick"], SS["s_loc"] = cands, 0, cands[0]
    SS["_v_place"] = {"text": text, "found": bool(cands)}


def _handle_answers_voice(ev, lang, crop_name):
    it = VI.parse_answers(ev["text"])
    SS["_v_answers"] = {"text": ev["text"], "items": it.items}
    if it.season:
        SS["s_season"] = it.season
    if it.water:
        SS["s_water"] = it.water
    if it.area:
        SS["s_area"], SS["s_unit"] = float(it.area), it.unit
    if it.crop:
        SS["s_my_crop"] = it.crop
    if it.slope:
        SS["s_slope"] = SS["_land"] = it.slope
    if it.confirm and SS.get("s_cands") and not SS.get("s_loc"):
        SS["s_loc"] = SS["s_cands"][min(SS.get("s_pick", 0), len(SS["s_cands"]) - 1)]
    if it.go:
        SS["_voice_go"] = True
    if it.language and it.language != lang:
        SS["_pending_lang"] = it.language                 # applied by app.py before the language widget is created
        st.rerun()


def _sow_text(T, e) -> str:
    if e.get("perennial"):
        return T("s.sow_long")
    if e.get("best_start_months"):
        return T("s.sow", months=month_text(T, e["best_start_months"]))
    return T("s.sow_na")


def render(T, lang, rec_set, traits, cfg, meta, crop_name, emoji):
    st.markdown(EXTRA_CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="hero"><div class="t">🌾 {html.escape(T("s.title"))}</div><div class="s">{html.escape(T("s.subtitle"))}</div></div>', unsafe_allow_html=True)

    st.caption(T("v.help"))

    # ---------------- step 1: where ----------------
    st.markdown(f'<div class="bigh">{html.escape(T("s.step1"))}</div>', unsafe_allow_html=True)
    how = st.radio("loc", ["name", "gps"], format_func=lambda h: T(f"s.how_{h}"), horizontal=True, key="s_how", label_visibility="collapsed")
    if how == "gps":
        st.caption(T("s.gps_hint"))
        try:
            from streamlit_geolocation import streamlit_geolocation
            gps = streamlit_geolocation()
            if gps and gps.get("latitude") is not None:
                try:
                    SS.s_loc = L.parse_gps_result(gps)
                except L.LocationError:
                    st.warning(T("err.gps"))
        except Exception:
            st.warning(T("err.gps"))
    else:
        st.markdown(f"**{T('v.mic_place')}**  ·  _{T('v.place_example')}_")
        ev = voice.listen(T, lang, "v_place")
        if ev:
            _handle_place_voice(ev)
        vp = SS.get("_v_place")
        if vp:
            st.caption(T("v.heard", text=vp["text"]))
            (st.success if vp["found"] else st.warning)(T("v.place_set", text=vp["text"]) if vp["found"] else T("v.place_none"))
        q = st.text_input("place", placeholder=T("s.place_ph"), key="s_place", label_visibility="collapsed")
        if st.button(T("s.find"), key="s_find"):
            try:
                SS.s_cands = L.geocode(q, restrict_to_india=True)
            except L.LocationError as exc:
                SS.s_cands = []
                st.error(T(_err_key(exc)))
        cands = SS.get("s_cands") or []
        if cands:
            labels = [f"{c.label}  ({c.latitude:.2f}, {c.longitude:.2f})" for c in cands]
            pick = st.selectbox(T("s.pick"), range(len(labels)), format_func=lambda i: labels[i], key="s_pick")
            if st.button(T("s.use_place"), key="s_use"):
                SS.s_loc = cands[pick]
    loc = SS.get("s_loc")
    st.success(T("s.loc_ok", label=loc.label)) if loc else st.info(T("s.loc_missing"))

    # ---------------- step 2: farm ----------------
    st.markdown(f'<div class="bigh">{html.escape(T("s.step2"))}</div>', unsafe_allow_html=True)
    st.markdown(f"**{T('v.mic_answers', example=T('v.example'))}**")
    ev = voice.listen(T, lang, "v_answers")
    if ev:
        _handle_answers_voice(ev, lang, crop_name)
    va = SS.get("_v_answers")
    if va:
        st.caption(T("v.heard", text=va["text"]))
        if va["items"]:
            st.success(T("v.understood", items=", ".join(f"{T('v.slot.' + slot)}: {_slot_text(T, slot, val, crop_name)}" for slot, val in va["items"])))
        else:
            st.warning(T("v.not_understood", example=T("v.example")))
    SS.setdefault("s_season", default_season())
    season = st.radio(T("s.season_q"), C.SEASONS, horizontal=True, key="s_season",
                      format_func=lambda s: T("s.season_opt", name=T(f"season.{s}"), months=month_text(T, C.SEASON_MONTHS[s])))
    water = st.radio(T("s.water_q"), ["low", "medium", "high"], format_func=lambda w: T(f"s.water_{w}"), horizontal=True, key="s_water")
    if "s_slope" not in SS:
        SS["s_slope"] = SS.get("_land", "flat")                       # survives a switch to the terrace screen and back
    slope = st.radio(T("s.slope_q"), list(LAND_SLOPES), format_func=lambda x: T(f"land.{x}"), horizontal=True, key="s_slope")
    SS["_land"] = slope
    c1, c2 = st.columns(2)
    SS.setdefault("s_area", 1.0)                                   # set by default OR by voice - never both (Streamlit warns otherwise)
    area = c1.number_input(T("s.land_q"), min_value=0.1, step=0.5, key="s_area")
    unit = c2.selectbox(T("farm.unit"), ["acre", "hectare"], format_func=lambda u: T(f"unit.{u}"), key="s_unit")
    crop_opts = sorted(traits, key=crop_name)
    my_crop = st.selectbox(T("s.crop_q"), [""] + crop_opts, format_func=lambda c: T("farm.no_crop") if c == "" else crop_name(c), key="s_my_crop")

    # ---------------- step 3: soil (optional) ----------------
    st.markdown(f'<div class="bigh">{html.escape(T("s.step3"))}</div>', unsafe_allow_html=True)
    with st.expander(T("s.soil_hint")):
        cols = st.columns(4)
        soil = {"N": cols[0].number_input(T("feature.N"), value=None, min_value=0.0, key="s_n"),
                "P": cols[1].number_input(T("feature.P"), value=None, min_value=0.0, key="s_p"),
                "K": cols[2].number_input(T("feature.K"), value=None, min_value=0.0, key="s_k"),
                "ph": cols[3].number_input(T("feature.ph"), value=None, min_value=0.0, max_value=14.0, format="%.1f", key="s_ph")}

    # ---------------- weather fallback box (only when the automatic lookup failed) ----------------
    manual = None
    if SS.get("s_need_manual"):
        st.warning(T("s.weather_fail"))
        st.markdown(f"**{T('s.manual_title')}**")
        m1, m2, m3 = st.columns(3)
        mt = m1.number_input(T("feature.temperature"), value=None, key="s_mt")
        mh = m2.number_input(T("feature.humidity"), value=None, min_value=0.0, max_value=100.0, key="s_mh")
        mr = m3.number_input(T("feature.rainfall"), value=None, min_value=0.0, key="s_mr")
        if None not in (mt, mh, mr):
            manual = {"values": {"temperature": mt, "humidity": mh, "rainfall": mr}, "clim": None, "source": "typed by the farmer",
                      "approximate": True, "annual_rain_mm": None}

    # ---------------- go ----------------
    voice_go = SS.pop("_voice_go", False)
    if voice_go and loc is None:
        st.warning(T("v.need_place"))
    if (st.button(T("s.go"), type="primary", disabled=loc is None, key="s_go") or voice_go) and loc is not None:
        weather = SS.get("s_weather_override") or manual            # (override is used by automated tests only)
        if weather is None:
            with st.spinner(T("s.working")):
                try:
                    weather = get_weather_for_season(loc.latitude, loc.longitude, season)
                    SS.s_need_manual = False
                except WeatherError:
                    SS.s_need_manual = True
                    st.rerun()
        try:
            SS.s_result = build_simple_result(weather, soil, season, water, area_to_hectares(area, unit), my_crop or None, rec_set, traits, cfg, land_slope=slope)
        except (InputValidationError, ValueError) as exc:
            SS.s_result = None
            st.error(T("err.fix_inputs")); st.caption(T("err.detail", detail=str(exc)))

    res = SS.get("s_result")
    if res:
        st.markdown(f'<div class="bigh">{html.escape(T("s.results"))}</div>', unsafe_allow_html=True)
        w = res["weather"]["values"]
        st.caption(T("s.weather_ok", t=f"{w['temperature']:g}", h=f"{w['humidity']:g}", r=f"{w['rainfall']:g}") + "  ·  " + w_source(res))
        if res["weather"]["approximate"]:
            st.warning(T("s.weather_approx"))
        if res["variant"] == "climate":
            st.info(T("s.soil_none"))
        if res.get("ignored"):
            st.caption(T("s.soil_partial", items=", ".join(T(f"feature.short.{f}") for f in res["ignored"])))

        cols = st.columns(3)
        for col, it in zip(cols, res["items"]):
            stars = "★" * it["stars"] + "☆" * (5 - it["stars"])
            lvl = f'<div class="sbig">💧 {html.escape(T("s.water_need", level=T("lvl." + it["water_need"])))}</div>' if it.get("water_need") else ""
            sb_ = it.get("slope", {}).get("bucket") if res.get("land_slope", "flat") != "flat" else None
            slope_tag = f'<div class="tag">{html.escape(T("s.slope_tag." + sb_))}</div>' if sb_ in ("fine", "care", "poor") else ""
            col.markdown(
                f'<div class="card {"first" if it["final_rank"] == 1 else ""}"><span class="rk">{html.escape(T("s.rank_n", n=it["final_rank"]))}</span>'
                f'<div class="cn">{emoji.get(it["crop"], "🌱")} {html.escape(crop_name(it["crop"]))}</div>'
                f'<div class="lb">{html.escape(T("s.fit"))}</div><div class="stars">{stars}</div>'
                f'<div class="sbig">🗓 {html.escape(_sow_text(T, it))}</div>{lvl}'
                f'<div class="tag">{html.escape(T("s.trust." + it["agreement"]))}</div>{slope_tag}</div>', unsafe_allow_html=True)
        for it in res["items"]:
            with st.expander(f"{emoji.get(it['crop'], '🌱')} {T('s.todo')}: {crop_name(it['crop'])}"):
                _what_to_do(T, lang, it["crop"])

        a = res.get("asked")
        if a:
            with st.container(border=True):
                st.markdown(f"### {emoji.get(a['crop'], '🌱')} {T('s.yours', crop=crop_name(a['crop']))}")
                st.markdown(f"**{T('s.verdict.' + a['verdict'])}**")
                if a["verdict"] != "good" and a.get("limiting"):
                    st.write(T("s.limit", factor=T("s.limit." + a["limiting"])))
                st.write("🗓 " + _sow_text(T, a))
                if res.get("land_slope", "flat") != "flat" and a.get("slope", {}).get("bucket") in ("fine", "care", "poor"):
                    st.write(T("s.slope_tag." + a["slope"]["bucket"]))
                with st.expander(f"{T('s.todo')}: {crop_name(a['crop'])}"):
                    _what_to_do(T, lang, a["crop"])

        voice.speak_button(T, lang, voice.build_speech(res, T, crop_name, lambda m: month_text(T, m)), LANGS[lang], key=f"v_speak_{lang}")
        shown = [it["crop"] for it in res["items"]] + ([a["crop"]] if a else [])
        render_terrace_guide(T, lang, res.get("land_slope", "flat"), shown, traits, crop_name, expanded=res.get("land_slope", "flat") != "flat")
        mm = res["mode_metrics"]
        st.caption(T("s.mode_info", top1=f"{round(mm['top1'] * 100)}%", top3=f"{round(mm['top3'] * 100)}%"))
        with st.expander(T("s.about")):
            st.write(T("s.about_text"))
    st.caption(T("s.disclaimer"))
    st.caption(T("s.more"))


def w_source(res) -> str:
    return res["weather"]["source"]
