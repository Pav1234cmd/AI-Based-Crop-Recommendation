"""Terrace-farming guide renderer (used by the simple AND the detailed screen). Content: data/knowledge_base/terrace_farming.json (qualitative,
no invented slopes/dimensions), translated through translate_kb. Crop classes come from crop_traits.json -> slope_class (configurable assumption)."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from . import organic_guidance as og
from . import voice, voice_intents as VI
from .i18n import LANGS, translate_kb
from .ranking import LAND_SLOPES, slope_assessment
from .terrace import PHASES, build_terrace_speech, crop_groups, default_phase, suitability_matrix, weight_table

SS = st.session_state

ORDER = ("slope_tolerant", "terrace_friendly", "slope_sensitive")


def render_terrace_guide(T, lang, land_slope, crops, traits, crop_name, expanded=False, as_expander=True):
    kb = translate_kb(og.terrace_guide(), lang)
    box = st.expander(T("t.title"), expanded=expanded) if as_expander else st.container()
    with box:
        st.markdown(f"**{T('t.what')}**")
        st.write(kb["intro"]["what"]); st.write(kb["intro"]["why"])
        st.markdown(f"**{T('t.for_you')}: {T('landname.' + land_slope)}**")
        st.info(kb["land_levels"][land_slope])
        by_class: dict[str, list[str]] = {}
        for c in crops:
            cls = (traits.get(c) or {}).get("slope_class")
            if cls:
                by_class.setdefault(cls, []).append(crop_name(c))
        if by_class:
            st.markdown(f"**{T('t.for_crops')}**")
            for cls in ORDER:
                if cls in by_class:
                    g = kb["crop_classes"][cls]
                    st.markdown(f"**{g['label']}** - {', '.join(by_class[cls])}")
                    st.write(g["text"])
        st.markdown(f"**{T('t.types')}**")
        for t in kb["types"]:
            st.markdown(f"- **{t['name']}** - {t['what']}")
        st.markdown(f"**{T('t.principles')}**")
        for x in kb["principles"]:
            st.write("• " + x)
        for key, label in (("before_rains", "t.before"), ("heavy_rain", "t.heavy"), ("after_rains", "t.after"), ("dry_season", "t.dry")):
            st.markdown(f"**{T(label)}**")
            for x in kb["seasonal"][key]:
                st.write("• " + x)
        st.markdown(f"**{T('t.organic')}**")
        for x in kb["organic"]:
            st.write("• " + x)
        st.markdown(f"**{T('t.mistakes')}**")
        for x in kb["mistakes"]:
            st.write("• " + x)
        a, b = st.columns(2)
        a.markdown(f"**{T('t.adv')}**\n" + "\n".join(f"- {x}" for x in kb["advantages"]))
        b.markdown(f"**{T('t.lim')}**\n" + "\n".join(f"- {x}" for x in kb["limitations"]))
        st.caption(kb["disclaimer"])


# =====================================================================================================================
#  Dedicated TERRACE FARMING screen: a SIMPLE level for farmers and a DETAILED level for students / experts
# =====================================================================================================================
_CSS = """<style>
.bigh{font-size:1.5rem;font-weight:800;margin:1.2rem 0 .3rem;border-left:6px solid #43a047;padding-left:.6rem}
.todo{font-size:1.15rem;margin:.35rem 0;padding:.55rem .8rem;border-radius:12px;background:rgba(46,125,50,.10);border:1px solid rgba(46,125,50,.35)}
.grp{border-radius:14px;padding:.7rem .9rem;border:1px solid rgba(46,125,50,.35);background:rgba(46,125,50,.07);height:100%}
.grp.care{background:rgba(249,168,37,.12);border-color:rgba(249,168,37,.55)}.grp.avoid{background:rgba(198,40,40,.08);border-color:rgba(198,40,40,.45)}
.grp .gh{font-weight:800;font-size:1.05rem;margin-bottom:.3rem}
</style>"""


def land_value() -> str:
    """The land type survives switching screens: Streamlit drops a widget's value when its screen is not shown, so a mirror copy is kept."""
    if "s_slope" not in SS:
        SS["s_slope"] = SS.get("_land", "flat")
    return SS["s_slope"]


def _go_to_crops():
    SS["ui_mode"] = "simple"


def _simple(T, lang, traits, cfg, crop_name, emoji):
    kb = translate_kb(og.terrace_guide(), lang)
    st.markdown(f'<div class="bigh">{html.escape(T("tr.step1"))}</div>', unsafe_allow_html=True)
    st.markdown(f"**{T('tr.mic', example=T('tr.example'))}**")
    ev = voice.listen(T, lang, "v_terrace")
    if ev:
        slope = VI.parse_answers(ev["text"]).slope
        if slope:
            SS["s_slope"] = slope
        SS["_v_terrace"] = {"text": ev["text"], "slope": slope}
    vt = SS.get("_v_terrace")
    if vt:
        st.caption(T("v.heard", text=vt["text"]))
        if vt["slope"]:
            st.success(T("v.understood", items=f"{T('v.slot.slope')}: {T('landname.' + vt['slope'])}"))
        else:
            st.warning(T("v.not_understood", example=T("tr.example")))
    land_value()
    land = st.radio(T("tr.step1"), list(LAND_SLOPES), format_func=lambda x: T(f"land.{x}"), horizontal=True, key="s_slope", label_visibility="collapsed")
    SS["_land"] = land

    st.markdown(f'<div class="bigh">{html.escape(T("tr.step2"))}</div>', unsafe_allow_html=True)
    SS.setdefault("tr_phase", default_phase())
    phase = st.radio(T("tr.step2"), list(PHASES), format_func=lambda p: T(f"tr.phase.{p}"), horizontal=True, key="tr_phase", label_visibility="collapsed")
    st.caption(T("tr.phase_hint"))

    st.markdown(f'<div class="bigh">{html.escape(T("tr.do_now"))} - {html.escape(T("tr.phase." + phase))}</div>', unsafe_allow_html=True)
    for x in kb["seasonal"][phase]:
        st.markdown(f'<div class="todo">✅ {html.escape(x)}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="bigh">{html.escape(T("tr.your_land"))}: {html.escape(T("landname." + land))}</div>', unsafe_allow_html=True)
    st.info(kb["land_levels"][land])

    st.markdown(f'<div class="bigh">{html.escape(T("tr.crops_title"))}</div>', unsafe_allow_html=True)
    groups = crop_groups(land, traits, cfg)
    if land == "flat":
        st.success(T("tr.flat_all"))
    else:
        for col, key in zip(st.columns(3), ("good", "care", "avoid")):
            items = "<br>".join(f"{emoji.get(c, '🌱')} {html.escape(crop_name(c))}" for c in groups[key]) or html.escape(T("tr.none"))
            col.markdown(f'<div class="grp {key}"><div class="gh">{html.escape(T("tr." + key))}</div>{items}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="bigh">{html.escape(T("tr.mistakes"))}</div>', unsafe_allow_html=True)
    for x in kb["mistakes"]:
        st.write("❌ " + x)

    voice.speak_button(T, lang, build_terrace_speech(T, kb, land, phase, groups, crop_name), LANGS[lang], key=f"v_tr_speak_{lang}")
    st.button(T("tr.find_crops"), type="primary", key="tr_find", on_click=_go_to_crops)
    st.caption(kb["disclaimer"])


def _detailed(T, lang, traits, cfg, crop_name, emoji):
    kb = translate_kb(og.terrace_guide(), lang)
    tabs = st.tabs([T(f"trd.tab.{k}") for k in ("concept", "types", "crops", "calendar", "organic", "model", "limits")])
    with tabs[0]:
        st.markdown(f"**{T('t.what')}**"); st.write(kb["intro"]["what"]); st.write(kb["intro"]["why"])
        st.markdown(f"**{T('t.principles')}**")
        for x in kb["principles"]:
            st.write("• " + x)
        st.markdown(f"**{T('t.mistakes')}**")
        for x in kb["mistakes"]:
            st.write("• " + x)
        a, b = st.columns(2)
        a.markdown(f"**{T('t.adv')}**\n" + "\n".join(f"- {x}" for x in kb["advantages"]))
        b.markdown(f"**{T('t.lim')}**\n" + "\n".join(f"- {x}" for x in kb["limitations"]))
    with tabs[1]:
        st.markdown(f"**{T('t.types')}**")
        st.dataframe(pd.DataFrame([{T("trd.col_type"): t["name"], T("trd.col_what"): t["what"]} for t in kb["types"]]), hide_index=True, width="stretch")
        st.markdown(f"**{T('t.for_you')}**")
        st.dataframe(pd.DataFrame([{T("trd.col_land"): T(f"landname.{k}"), T("trd.col_advice"): kb["land_levels"][k]} for k in LAND_SLOPES]), hide_index=True, width="stretch")
    with tabs[2]:
        by_class = {}
        for c in sorted(traits, key=crop_name):
            by_class.setdefault(traits[c].get("slope_class"), []).append(crop_name(c))
        for cls in ORDER:
            g = kb["crop_classes"][cls]
            st.markdown(f"**{T('trd.class.' + cls)}** - {', '.join(by_class.get(cls, []))}")
            st.write(g["text"])
        st.caption(T("trd.matrix_caption"))
        m = suitability_matrix(traits, cfg)
        table = pd.DataFrame({T("trd.col_class"): [T("trd.class." + c) for c in m["slope_class"]],
                              **{T(f"landname.{l}"): m[l].values for l in LAND_SLOPES}}, index=[crop_name(c) for c in m.index])
        table.index.name = T("trd.col_crop")
        try:
            st.dataframe(table.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=1, subset=[T(f"landname.{l}") for l in LAND_SLOPES]).format(precision=1), width="stretch")
        except Exception:                                                  # styling needs optional packages; the numbers matter more than the colours
            st.dataframe(table, width="stretch")
        SS.setdefault("trd_land", SS.get("_land", "steep"))
        land = st.selectbox(T("trd.pick_land"), list(LAND_SLOPES), format_func=lambda x: T(f"landname.{x}"), key="trd_land")
        st.bar_chart(pd.DataFrame({T("trd.col_crop"): [crop_name(c) for c in m.index], T("trd.col_class"): m[land].values}).set_index(T("trd.col_crop")))
    with tabs[3]:
        rows = []
        for key, label in (("before_rains", "t.before"), ("heavy_rain", "t.heavy"), ("after_rains", "t.after"), ("dry_season", "t.dry")):
            rows += [{T("trd.col_phase"): T(label), T("trd.col_action"): x} for x in kb["seasonal"][key]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with tabs[4]:
        st.markdown(f"**{T('t.organic')}**")
        for x in kb["organic"]:
            st.write("• " + x)
    with tabs[5]:
        st.write(T("trd.model_text"))
        wt = weight_table(cfg)
        st.markdown(f"**{T('trd.weights')}**")
        st.dataframe(pd.DataFrame([{T("trd.col_component"): T(f"comp.{k}"), T("trd.col_weight"): round(v, 1)} for k, v in wt.items()]), hide_index=True, width="stretch")
        st.markdown(f"**{T('trd.whatif')}**")
        c1, c2 = st.columns(2)
        crop = c1.selectbox(T("trd.pick_crop"), sorted(traits, key=crop_name), format_func=crop_name, key="trd_crop")
        land2 = c2.selectbox(T("trd.pick_land"), list(LAND_SLOPES), format_func=lambda x: T(f"landname.{x}"), key="trd_land2")
        a = slope_assessment(crop, land2, traits, cfg)
        st.success(T("trd.slope_score", score=f"{a['score']:.1f}", bucket=T(f"trd.bucket.{a['bucket']}")))
        st.caption(T("trd.weight_share", share=f"{wt['slope']:.1f}"))
    with tabs[6]:
        st.write(T("trd.assumptions"))
        st.markdown(f"**{T('trd.sources')}**")
        for src in og.terrace_guide()["sources"]:
            st.write(f"• {src['name']} ({src['where']})")
        st.caption(kb["disclaimer"])


def render_terrace_screen(T, lang, traits, cfg, crop_name, emoji):
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="hero"><div class="t">{html.escape(T("tr.title"))}</div><div class="s">{html.escape(T("tr.subtitle"))}</div></div>', unsafe_allow_html=True)
    level = st.radio(T("tr.level_label"), ["simple", "detailed"], format_func=lambda x: T(f"tr.level_{x}"), horizontal=True, key="tr_level")
    (_simple if level == "simple" else _detailed)(T, lang, traits, cfg, crop_name, emoji)
