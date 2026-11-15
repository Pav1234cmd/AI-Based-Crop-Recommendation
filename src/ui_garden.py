"""Dedicated TERRACE GARDENING screen (roof / balcony / terrace container gardens): a SIMPLE level for home gardeners and farmers and a
DETAILED level for students / experts. Plant-fit logic: src/garden.py (config/garden_weights.yaml); guide text: data/knowledge_base/terrace_garden.json.
All text is translated (English / Kannada / Hindi); the microphone describes the terrace and a Listen button reads the advice aloud."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from . import config as C
from . import garden as G
from . import organic_guidance as og
from . import voice, voice_intents as VI
from .i18n import LANGS, translate_kb
from .simple_flow import default_season
from .ui_simple import month_text

SS = st.session_state
KEYS = ("g_sun", "g_size", "g_eff", "g_roof", "g_season", "g_exp", "g_goals")
_CSS = """<style>
.bigh{font-size:1.5rem;font-weight:800;margin:1.2rem 0 .3rem;border-left:6px solid #43a047;padding-left:.6rem}
.todo{font-size:1.1rem;margin:.35rem 0;padding:.5rem .8rem;border-radius:12px;background:rgba(46,125,50,.10);border:1px solid rgba(46,125,50,.35)}
.pcard{border-radius:14px;padding:.7rem .9rem;border:1px solid rgba(46,125,50,.35);background:rgba(46,125,50,.07);margin-bottom:.6rem}
.pcard.possible{background:rgba(249,168,37,.12);border-color:rgba(249,168,37,.55)}.pcard.not_now{background:rgba(198,40,40,.07);border-color:rgba(198,40,40,.4)}
.pcard .pn{font-size:1.2rem;font-weight:800}.pcard .pl{font-size:.92rem;opacity:.9}.pcard .pw{font-size:.9rem;margin-top:.25rem}
</style>"""
CARE_KEY = {"kharif": "monsoon", "rabi": "winter", "zaid": "summer"}


def _restore():
    """Choices survive switching screens (Streamlit drops a widget's value when its screen is not shown), so a mirror copy is kept."""
    mirror = SS.get("_garden", {})
    defaults = {"g_sun": "full", "g_size": "medium", "g_eff": "some", "g_roof": "unsure", "g_exp": "beginner", "g_goals": [], "g_season": default_season()}
    for k, v in defaults.items():
        if k not in SS:
            SS[k] = mirror.get(k, v)


def _profile() -> G.GardenProfile:
    return G.GardenProfile(SS["g_sun"], SS["g_size"], SS["g_eff"], SS["g_roof"], SS["g_season"], SS["g_exp"], list(SS["g_goals"]))


def _apply_voice(it):
    if it.sun:
        SS["g_sun"] = it.sun
    if it.size:
        SS["g_size"] = it.size
    if it.effort:
        SS["g_eff"] = it.effort
    if it.roof:
        SS["g_roof"] = it.roof
    if it.experience:
        SS["g_exp"] = it.experience
    if it.season:
        SS["g_season"] = it.season
    if it.goals:
        SS["g_goals"] = list(dict.fromkeys(list(SS.get("g_goals", [])) + it.goals))


def _label(T, slot, val):
    return {"sun": f"g.sun.{val}", "size": f"g.size.{val}", "effort": f"g.eff.{val}", "roof": f"g.roof.{val}", "experience": f"g.exp.{val}", "season": f"season.{val}",
            "goal": f"g.cat.{val}"}[slot]


def _card(T, r, plant_name, key):
    p = r["plant"]
    lines = [T("g.card.container", size=T(f"g.sizeword.{p['container']}")), T("g.card.sun", sun=T(f"g.plantsun.{p['sun']}")), T("g.card.water", level=T(f"lvl.{p['water']}")),
             T("g.card.harvest", when=T(f"g.harvest.{p['harvest']}")), T("g.card.diff", level=T(f"g.diff.{p['difficulty']}"))]
    why = T("g.why.ok") if key == "good" else "; ".join(T(f"g.why.{c}") for c in r["reasons"]) or T("g.why.ok")
    detail = "<br>".join(html.escape(x) for x in lines) if key == "good" else ""
    return (f'<div class="pcard {key}"><div class="pn">{p["emoji"]} {html.escape(plant_name(r["id"]))}</div>'
            f'<div class="pl">{detail}</div><div class="pw"><b>{html.escape(T("g.why.label"))}</b> {html.escape(why)}</div></div>')


def _simple(T, lang, kb, plant_name):
    st.info(kb["difference"])
    st.markdown(f'<div class="bigh">{html.escape(T("g.step1"))}</div>', unsafe_allow_html=True)
    st.markdown(f"**{T('g.mic', example=T('g.example'))}**")
    ev = voice.listen(T, lang, "v_garden")
    if ev:
        it = VI.parse_garden(ev["text"])
        if it.understood:
            _apply_voice(it)
        SS["_v_garden"] = {"text": ev["text"], "items": it.items}
    vg = SS.get("_v_garden")
    if vg:
        st.caption(T("v.heard", text=vg["text"]))
        if vg["items"]:
            st.success(T("v.understood", items=", ".join(T(_label(T, s_, v_)) for s_, v_ in vg["items"])))
        else:
            st.warning(T("v.not_understood", example=T("g.example")))
    _restore()
    st.radio(T("g.sun_q"), list(G.SUN_LEVELS), format_func=lambda x: T(f"g.sun.{x}"), horizontal=True, key="g_sun")
    st.radio(T("g.size_q"), list(G.SIZES), format_func=lambda x: T(f"g.size.{x}"), horizontal=True, key="g_size")
    st.radio(T("g.water_q"), list(G.EFFORTS), format_func=lambda x: T(f"g.eff.{x}"), horizontal=True, key="g_eff")
    st.radio(T("g.roof_q"), list(G.ROOFS), format_func=lambda x: T(f"g.roof.{x}"), horizontal=True, key="g_roof")
    st.radio(T("g.season_q"), list(C.SEASONS), horizontal=True, key="g_season",
             format_func=lambda s: T("s.season_opt", name=T(f"season.{s}"), months=month_text(T, C.SEASON_MONTHS[s])))
    st.radio(T("g.exp_q"), list(G.EXPERIENCES), format_func=lambda x: T(f"g.exp.{x}"), horizontal=True, key="g_exp")
    st.multiselect(T("g.goal_q"), list(G.GOALS), format_func=lambda x: T(f"g.cat.{x}"), key="g_goals")
    SS["_garden"] = {k: SS[k] for k in KEYS}

    profile, cfg = _profile(), G.load_garden_config()
    cap = G.effective_container(profile, cfg)
    if profile.roof != "strong":
        st.warning(kb["safety"][0])
    if cap != profile.container:
        st.info(T("g.cap_note", size=T(f"g.size.{cap}")))
    results = G.recommend(profile)
    grouped = G.groups(results)

    st.markdown(f'<div class="bigh">{html.escape(T("g.results"))}</div>', unsafe_allow_html=True)
    for key, label in (("good", "g.best"), ("possible", "g.possible"), ("not_now", "g.notnow")):
        st.markdown(f"**{T(label)}** ({len(grouped[key])})")
        if not grouped[key]:
            st.caption(T("g.none"))
            continue
        cols = st.columns(3 if key == "good" else 2)
        for i, r in enumerate(grouped[key]):
            cols[i % len(cols)].markdown(_card(T, r, plant_name, key), unsafe_allow_html=True)

    st.markdown(f'<div class="bigh">{html.escape(T("g.howto"))}</div>', unsafe_allow_html=True)
    for x in kb["start_steps"]:
        st.markdown(f'<div class="todo">✅ {html.escape(x)}</div>', unsafe_allow_html=True)
    cats = list(dict.fromkeys(r["plant"]["category"] for r in grouped["good"] + grouped["possible"]))
    if cats:
        st.markdown(f'<div class="bigh">{html.escape(T("g.tips_for"))}</div>', unsafe_allow_html=True)
        for c in cats:
            st.write(f"• **{T('g.cat.' + c)}** - {kb['category_tips'][c]}")
    care = CARE_KEY[profile.season]
    st.markdown(f'<div class="bigh">{html.escape(T("g.season_care"))}: {html.escape(T("g.care." + care))}</div>', unsafe_allow_html=True)
    for x in kb["seasonal"][care]:
        st.write("• " + x)
    st.markdown(f'<div class="bigh">{html.escape(T("g.mistakes"))}</div>', unsafe_allow_html=True)
    for x in kb["mistakes"]:
        st.write("❌ " + x)
    voice.speak_button(T, lang, G.build_garden_speech(T, kb, grouped, profile, plant_name), LANGS[lang], key=f"v_g_speak_{lang}")
    st.caption(kb["disclaimer"])


def _detailed(T, lang, kb, plant_name):
    _restore()
    profile, cfg = _profile(), G.load_garden_config()
    plants = G.load_plants()
    tabs = st.tabs([T(f"gd.tab.{k}") for k in ("concept", "safety", "containers", "plants", "model", "care", "calendar", "limits")])
    with tabs[0]:
        st.markdown(f"**{T('t.what')}**"); st.write(kb["intro"]["what"]); st.write(kb["intro"]["why"]); st.info(kb["difference"])
        st.markdown(f"**{T('g.howto')}**")
        for x in kb["start_steps"]:
            st.write("• " + x)
        a, b = st.columns(2)
        a.markdown(f"**{T('t.adv')}**\n" + "\n".join(f"- {x}" for x in kb["advantages"]))
        b.markdown(f"**{T('t.lim')}**\n" + "\n".join(f"- {x}" for x in kb["limitations"]))
        st.markdown(f"**{T('g.mistakes')}**")
        for x in kb["mistakes"]:
            st.write("• " + x)
    with tabs[1]:
        for x in kb["safety"]:
            st.write("• " + x)
    with tabs[2]:
        for x in kb["containers"] + kb["medium"]:
            st.write("• " + x)
    with tabs[3]:
        rows = []
        for p in sorted(plants, key=lambda q: (q["category"], plant_name(q["id"]))):
            seasons = T("gd.season_all") if "all_year" in p["seasons"] else ", ".join(T(f"season.{s}") for s in p["seasons"])
            rows.append({T("gd.col_plant"): f"{p['emoji']} {plant_name(p['id'])}", T("gd.col_type"): T(f"g.cat.{p['category']}"), T("gd.col_sun"): T(f"g.plantsun.{p['sun']}"),
                         T("gd.col_container"): T(f"g.sizeword.{p['container']}"), T("gd.col_water"): T(f"lvl.{p['water']}"), T("gd.col_season"): seasons,
                         T("gd.col_harvest"): T(f"g.harvest.{p['harvest']}"), T("gd.col_diff"): T(f"g.diff.{p['difficulty']}")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for c, tip in kb["category_tips"].items():
            st.write(f"• **{T('g.cat.' + c)}** - {tip}")
    with tabs[4]:
        st.write(T("gd.model_text"))
        st.caption(T("gd.thresholds", good=cfg["thresholds"]["good"], possible=cfg["thresholds"]["possible"]))
        st.markdown(f"**{T('gd.weights')}**")
        st.dataframe(pd.DataFrame([{T("gd.col_component"): T(f"gd.comp.{k}"), T("gd.col_weight"): round(v, 1)} for k, v in G.weight_percent(cfg).items()]), hide_index=True, width="stretch")
        st.markdown(f"**{T('gd.whatif')}**")
        plant_id = st.selectbox(T("gd.pick_plant"), [p["id"] for p in sorted(plants, key=lambda q: plant_name(q["id"]))], format_func=plant_name, key="gd_plant")
        r = G.assess(next(p for p in plants if p["id"] == plant_id), profile, cfg)
        st.success(T("gd.result_line", plant=plant_name(plant_id), group=T(f"g.group.{r['group']}"), score=f"{r['score']:.2f}"))
        st.markdown(f"**{T('gd.components')}**")
        st.dataframe(pd.DataFrame([{T("gd.col_component"): T(f"gd.comp.{k}"), T("gd.col_score"): round(v, 2)} for k, v in r["components"].items()]), hide_index=True, width="stretch")
        if r["reasons"]:
            st.write(f"**{T('g.why.label')}** " + "; ".join(T(f"g.why.{c}") for c in r["reasons"]))
    with tabs[5]:
        for head, key in ((T("gd.care.watering"), "watering"), (T("gd.care.feeding"), "feeding"), (T("gd.care.pests"), "pests")):
            st.markdown(f"**{head}**")
            for x in kb[key]:
                st.write("• " + x)
    with tabs[6]:
        rows = []
        for key in ("summer", "monsoon", "winter"):
            rows += [{T("trd.col_phase"): T(f"g.care.{key}"), T("trd.col_action"): x} for x in kb["seasonal"][key]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with tabs[7]:
        st.write(T("gd.assumptions"))
        st.markdown(f"**{T('gd.sources')}**")
        for src in og.garden_guide()["sources"]:
            st.write(f"• {src['name']} ({src['where']})")
        st.caption(kb["disclaimer"])


def render_garden_screen(T, lang, crop_name=None):
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="hero"><div class="t">{html.escape(T("g.title"))}</div><div class="s">{html.escape(T("g.subtitle"))}</div></div>', unsafe_allow_html=True)
    level = st.radio(T("tr.level_label"), ["simple", "detailed"], format_func=lambda x: T(f"g.level_{x}"), horizontal=True, key="g_level")
    kb = translate_kb(og.garden_guide(), lang)
    plant_name = lambda pid: T(f"plant.{pid}")
    (_simple if level == "simple" else _detailed)(T, lang, kb, plant_name)
