from __future__ import annotations

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import data_loader as dl

PAGE_ICON = "☀️"
PLANT_NAME = "Solar PV Fault Analytics Demo"


def setup_page(title: str):
    st.set_page_config(page_title=f"{title} · {PLANT_NAME}", page_icon=PAGE_ICON, layout="wide")
    _inject_css()
    _sidebar()


def _inject_css():
    st.markdown("""
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(120,120,120,0.06);
        border: 1px solid rgba(120,120,120,0.15);
        border-radius: 10px;
        padding: 12px 16px;
    }
    .plant-header {display:flex; align-items:baseline; gap:10px; margin-bottom: 0.2rem;}
    .plant-header h1 {margin:0; font-size: 1.5rem;}
    .plant-sub {color: gray; font-size: 0.85rem; margin-bottom: 1rem;}
    .badge {display:inline-block; padding:2px 10px; border-radius:12px; font-size:0.75rem; font-weight:600; color:white;}
    </style>
    """, unsafe_allow_html=True)


def _sidebar():
    with st.sidebar:
        st.markdown(f"### {PAGE_ICON} {PLANT_NAME}")
        st.caption("Synthetic telemetry · Demonstration only")

        if not dl.outputs_exist():
            st.warning("No simulation output found yet.")
            if st.button("▶ Run simulation", use_container_width=True):
                with st.spinner("Running Phase 6 → 7 → 8 → 9 pipeline..."):
                    dl.run_pipeline(seed=42)
                st.rerun()
            st.stop()

        meta = dl.load_run_meta(dl.cache_key())
        st.caption(f"Simulated day: **{meta['date']}**  \nSeed: `{meta['seed']}`  ·  {meta['n_cycles']} cycles")

        with st.expander("⚙️ Re-run simulation"):
            seed = st.number_input("Random seed", min_value=1, max_value=9999, value=int(meta["seed"]))
            if st.button("Regenerate", use_container_width=True):
                with st.spinner("Re-running Phase 6 → 7 → 8 → 9 pipeline..."):
                    dl.run_pipeline(seed=int(seed))
                st.cache_data.clear()
                st.rerun()

        st.divider()
        st.caption(
            "⚠️ Prototype validated against **synthetic** data only — "
            "no live InfluxDB connection exists yet (see Phase 10 honesty note)."
        )


def header(title: str, subtitle: str = ""):
    st.markdown(f"<div class='plant-header'><h1>{title}</h1></div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='plant-sub'>{subtitle}</div>", unsafe_allow_html=True)


def alarm_badge(level: str) -> str:
    color = dl.ALARM_COLORS.get(level, "#999")
    return f"<span class='badge' style='background:{color}'>{level}</span>"
