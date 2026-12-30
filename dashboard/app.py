import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import data_loader as dl
from utils import ui

ui.setup_page("Plant Overview")
ui.header("Plant Overview", "Fleet-wide status · Phase 6 UnifiedPVEngine + Phase 7 Event Analytics")

key = dl.cache_key()
decisions = dl.load_decisions(key)
summary = dl.load_summary(key)
fleet_kpi = dl.load_fleet_kpi(key)
event_log = dl.load_event_log(key)
registry = dl.load_string_registry(key)

# ---------------------------------------------------------------- KPI row
last_cycle_ts = summary["timestamp"].max()
active_events = event_log[event_log["is_open"] | (event_log["closed_at"] >= last_cycle_ts - pd.Timedelta(minutes=5))]
latest_decisions = decisions[decisions["timestamp"] == decisions["timestamp"].max()]
n_confirmed = int((latest_decisions["alarm_level"] == "CONFIRMED_FAULT").sum())
n_fast = int((latest_decisions["alarm_level"] == "FAST_FAULT").sum())
n_risk = int((latest_decisions["alarm_level"] == "RISK_FLAG").sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Fleet Availability", f"{fleet_kpi['fleet_availability_pct']:.1f}%")
c2.metric("Fleet Specific Yield", f"{fleet_kpi['fleet_specific_yield_kwh_kwp']:.2f} kWh/kWp")
c3.metric("Energy Today", f"{fleet_kpi['total_energy_kwh']:.1f} kWh")
c4.metric("Active Faults", f"{n_confirmed + n_fast}", delta=f"{n_risk} risk flags", delta_color="off")
c5.metric("Energy Lost to Faults", f"{fleet_kpi['total_energy_loss_wh']:.0f} Wh")

st.divider()

# ---------------------------------------------------------------- alarm heatmap
st.subheader("Fleet Alarm Heatmap")
st.caption("String × time, coloured by the highest-severity signal active that cycle. "
           "This is the real-time picture an operator would watch on the SCADA wall display.")

thea_ids = registry[registry["inverter_type"] == "Analog"]["string_id"].tolist()
pivot = decisions[decisions["string_id"].isin(thea_ids)].pivot_table(
    index="string_id", columns="timestamp", values="alarm_level", aggfunc="first", observed=False
)
pivot = pivot.reindex(thea_ids)
level_to_num = {lvl: i for i, lvl in enumerate(dl.ALARM_ORDER)}
z = pivot.astype(object).map(lambda v: level_to_num.get(v, None)).astype(float).values
colorscale = [[i / (len(dl.ALARM_ORDER) - 1), dl.ALARM_COLORS[lvl]] for i, lvl in enumerate(dl.ALARM_ORDER)]

fig = go.Figure(data=go.Heatmap(
    z=z,
    x=pivot.columns,
    y=pivot.index,
    colorscale=colorscale,
    zmin=0, zmax=len(dl.ALARM_ORDER) - 1,
    colorbar=dict(tickvals=list(level_to_num.values()), ticktext=dl.ALARM_ORDER, title="Alarm"),
    hovertemplate="%{y} · %{x}<br>%{text}<extra></extra>",
    text=pivot.values,
))
fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title=None, yaxis_title=None)
st.plotly_chart(fig, use_container_width=True)

st.divider()

col_a, col_b = st.columns([2, 1])

with col_a:
    st.subheader("Fleet Power vs. Irradiance")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=summary["timestamp"], y=summary["fleet_p_norm_median"],
                               name="Fleet median P_norm", line=dict(color="#2ca02c", width=2)))
    fig2.add_trace(go.Scatter(x=summary["timestamp"], y=summary["irradiance_wm2"] / 950.0,
                               name="Irradiance (norm.)", line=dict(color="#f2c94c", width=1, dash="dot")))
    cloud_pts = summary[summary["cloud_event"]]
    if not cloud_pts.empty:
        fig2.add_trace(go.Scatter(x=cloud_pts["timestamp"], y=cloud_pts["fleet_p_norm_median"],
                                   mode="markers", name="Cloud event (suppressed)",
                                   marker=dict(color="#8ecae6", size=6, symbol="circle-open", line=dict(width=2))))
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Normalised (0-1)",
                        legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig2, use_container_width=True)

with col_b:
    st.subheader("Active / Recent Events")
    if active_events.empty:
        st.success("No active events this cycle.")
    else:
        for _, ev in active_events.sort_values("opened_at", ascending=False).head(8).iterrows():
            color = dl.EVENT_COLORS.get(ev["event_type"], "#999")
            state = "🔴 OPEN" if ev["is_open"] else "closed"
            st.markdown(
                f"<div style='border-left:4px solid {color}; padding:4px 10px; margin-bottom:6px;'>"
                f"<b>{ev['event_type']}</b> · {state}<br>"
                f"<span style='color:gray;font-size:0.8rem'>{ev['opened_at'].strftime('%H:%M')} · "
                f"{ev['n_affected_strings']} string(s)</span></div>",
                unsafe_allow_html=True,
            )

st.divider()
st.subheader("Fleet Alarm Counts Over the Day")
counts = summary[["timestamp", "n_confirmed_faults", "n_fast_faults", "n_risk_flags", "n_data_gaps"]]
fig3 = go.Figure()
for col, label, color in [
    ("n_confirmed_faults", "Confirmed faults", dl.ALARM_COLORS["CONFIRMED_FAULT"]),
    ("n_fast_faults", "Fast faults", dl.ALARM_COLORS["FAST_FAULT"]),
    ("n_risk_flags", "Risk flags", dl.ALARM_COLORS["RISK_FLAG"]),
    ("n_data_gaps", "Data gaps", dl.ALARM_COLORS["DATA_GAP"]),
]:
    fig3.add_trace(go.Scatter(x=counts["timestamp"], y=counts[col], name=label,
                               stackgroup="one", line=dict(width=0.5, color=color)))
fig3.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.2))
st.plotly_chart(fig3, use_container_width=True)
