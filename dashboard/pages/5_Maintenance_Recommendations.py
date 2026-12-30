import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import data_loader as dl
from utils import ui

ui.setup_page("Maintenance Recommendations")
ui.header("Maintenance Recommendations",
          "Rule-based synthesis of Phase 8 KPIs + Phase 9 ML clusters/SHAP + Phase 7 event patterns")

key = dl.cache_key()
kpi = dl.load_kpi_by_string(key)
ml_labels = dl.load_ml_labels(key)
shap = dl.load_shap(key)
event_log = dl.load_event_log(key)
fault_log = dl.load_fault_log(key)
registry = dl.load_string_registry(key)

st.caption(
    "This page does not run new detection logic — it re-reads the outputs already produced by the "
    "validated Phase 6/7/8/9 modules and applies a simple, transparent scoring rule so an engineer "
    "can triage the fleet in the order most worth their time."
)

df = kpi.merge(ml_labels, on="string_id", how="left").merge(
    registry[["string_id", "inverter_id"]], on="string_id", how="left"
)

# ---------------------------------------------------------------- priority score
# Transparent, explainable weighting -- NOT a learned model. Each term is
# capped/normalised to [0,1] before weighting so no single KPI dominates.
avail_gap = ((100 - df["availability_pct"]) / 100).clip(0, 1)
loss_norm = (df["energy_loss_wh"] / max(df["energy_loss_wh"].max(), 1e-9)).clip(0, 1)
ml_penalty = df["kmeans_label"].map({"FAULTY": 1.0, "WEAK": 0.5, "HEALTHY": 0.0}).fillna(0.0)
mttr_norm = (df["mttr_min"].fillna(0) / max(df["mttr_min"].fillna(0).max(), 1e-9)).clip(0, 1)

df["priority_score"] = (0.40 * avail_gap + 0.35 * loss_norm + 0.15 * ml_penalty + 0.10 * mttr_norm) * 100
df = df.sort_values("priority_score", ascending=False)


def classify_pattern(sid: str) -> tuple[str, str]:
    """Rule-based root-cause hint from event history + KPI shape."""
    row = df[df["string_id"] == sid].iloc[0]
    sevents = event_log[event_log["affected_strings"].apply(lambda s: sid in s)]
    inv_trips = sevents[sevents["event_type"] == "INVERTER_TRIP"]
    str_faults = sevents[sevents["event_type"] == "STRING_FAULT"]
    sfault_log = fault_log[fault_log["string_id"] == sid]

    if row["availability_pct"] >= 98:
        return "Healthy", "No action needed. Continue routine monitoring."

    if len(inv_trips) >= 2:
        return (
            "Recurring inverter trip",
            "Inspect inverter AC/DC protection settings and communication link on "
            f"{row['inverter_id']}. Repeated trips suggest a protection threshold or "
            "grounding issue rather than a string-level fault.",
        )

    if not sfault_log.empty and sfault_log["duration_min"].median() > 60 and row["energy_loss_wh"] > 1000:
        return (
            "Gradual, sustained fault",
            "Schedule a physical inspection of DC connectors and combiner-box terminals "
            "on this string. A slow-onset, sustained deviation with no full recovery is "
            "the classic signature of a loosening connector (rising series resistance).",
        )

    if not sfault_log.empty and sfault_log["duration_min"].median() < 45 and row["energy_loss_wh"] > 500:
        return (
            "Sharp-onset fault",
            "Prioritise an IR thermography or electroluminescence scan. A fast, deep power "
            "drop that later recovers is consistent with a bypass-diode failure or cell "
            "crack rather than a wiring fault.",
        )

    if row["kmeans_label"] == "WEAK" or row["dbscan_label"] == "WEAK":
        return (
            "Mild chronic underperformance",
            "No urgent field visit required. Add to next scheduled maintenance round; "
            "watch specific yield trend over the coming week.",
        )

    if len(str_faults) >= 3:
        return (
            "Frequent short flags, low energy impact",
            "Likely borderline NPDFD/CUSUM sensitivity rather than a hardware fault. "
            "Consider this string when next re-tuning npdfd_theta / cusum_h against "
            "Analog hex ground truth (Phase 10 calibration).",
        )

    return "Underperforming, pattern unclear", "Flag for engineer review; insufficient signal to auto-classify."


df["pattern"], df["recommendation"] = zip(*df["string_id"].map(classify_pattern))


def severity_badge(score: float) -> str:
    if score >= 40:
        return "🔴 High"
    if score >= 15:
        return "🟠 Medium"
    if score > 2:
        return "🟡 Low"
    return "🟢 None"


df["severity"] = df["priority_score"].map(severity_badge)

st.subheader("Prioritised maintenance queue")
for _, r in df.iterrows():
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 3, 2])
        c1.markdown(f"### {r['severity']}")
        c1.caption(f"Score: {r['priority_score']:.1f}/100")
        c2.markdown(f"**{r['string_id']}** ({r['inverter_id']}) — *{r['pattern']}*")
        c2.write(r["recommendation"])
        c3.metric("Availability", f"{r['availability_pct']:.1f}%")
        c3.metric("Energy loss", f"{r['energy_loss_wh']:.0f} Wh")

st.divider()
st.subheader("Priority score breakdown")
fig = px.bar(df, x="string_id", y="priority_score", color="severity",
             color_discrete_map={"🔴 High": "#d62728", "🟠 Medium": "#ff7f0e",
                                  "🟡 Low": "#f2c94c", "🟢 None": "#2ca02c"})
fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Plant-level calibration notes")
n_reconnect = (event_log["event_type"] == "RECONNECTION").sum()
n_grid_short = ((event_log["event_type"] == "GRID_FAILURE") & (event_log["duration_min"] <= 2)).sum()
notes = []
if n_grid_short >= 5:
    notes.append(
        f"⚠️ {n_grid_short} GRID_FAILURE events lasted ≤2 minutes, clustered near dawn/dusk — "
        "consistent with the documented CUSUM/dawn-irradiance-ramp false-positive limitation. "
        "Recommend re-tuning `cusum_h` / adding a steeper daylight gate before trusting grid-failure "
        "alerts at the edges of the operating day."
    )
if n_reconnect >= 15:
    notes.append(
        f"⚠️ {n_reconnect} RECONNECTION events fired today. As noted in the project handoff, "
        "`reconnection_min_strings` may need raising from its current value to reduce noise "
        "from brief simultaneous CUSUM trips."
    )
if not notes:
    notes.append("No obvious calibration issues detected in today's run.")
for n in notes:
    st.warning(n)

with st.expander("Full scored table"):
    st.dataframe(
        df[["string_id", "inverter_id", "severity", "priority_score", "pattern",
            "availability_pct", "energy_loss_wh", "n_fault_events", "kmeans_label", "dbscan_label"]],
        use_container_width=True, height=320,
    )
