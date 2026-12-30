import os
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import data_loader as dl
from utils import ui

ui.setup_page("Performance Metrics")
ui.header("Performance Metrics", "Phase 8 KPI Engine — six IEC 61724-aligned metrics")

key = dl.cache_key()
kpi_by_string = dl.load_kpi_by_string(key)
fleet_kpi = dl.load_fleet_kpi(key)
history = dl.load_kpi_history(key)

# ---------------------------------------------------------------- fleet gauges
g1, g2, g3 = st.columns(3)
with g1:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=fleet_kpi["fleet_availability_pct"],
        title={"text": "Fleet Availability (%)"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#2ca02c"},
               "steps": [{"range": [0, 90], "color": "#fdecea"}, {"range": [90, 98], "color": "#fff8e1"},
                         {"range": [98, 100], "color": "#e8f5e9"}],
               "threshold": {"line": {"color": "black", "width": 2}, "value": 98}}))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
with g2:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=fleet_kpi["fleet_specific_yield_kwh_kwp"],
        title={"text": "Fleet Specific Yield (kWh/kWp)"},
        gauge={"axis": {"range": [0, 6]}, "bar": {"color": "#1f77b4"}}))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
with g3:
    fig = go.Figure(go.Indicator(
        mode="number+delta", value=fleet_kpi["total_energy_loss_wh"],
        title={"text": "Total Energy Loss (Wh)"},
        number={"suffix": " Wh"}))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("All six KPIs, per string")
kpi_cols = ["specific_yield_kwh_kwp", "availability_pct", "energy_loss_wh",
            "fault_duration_min", "mtbf_hours", "mttr_min"]
labels = {
    "specific_yield_kwh_kwp": "Specific Yield (kWh/kWp)",
    "availability_pct": "Availability (%)",
    "energy_loss_wh": "Energy Loss (Wh)",
    "fault_duration_min": "Fault Duration (min)",
    "mtbf_hours": "MTBF (h)",
    "mttr_min": "MTTR (min)",
}
grid = st.columns(3)
for i, col in enumerate(kpi_cols):
    with grid[i % 3]:
        fig = px.bar(kpi_by_string.sort_values(col, ascending=False), x="string_id", y=col,
                     title=labels[col], color=col, color_continuous_scale="RdYlGn_r" if "loss" in col or "duration" in col or "mttr" in col else "RdYlGn")
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("KPI evolution over the day (fleet-wide)")
c1, c2 = st.columns(2)
with c1:
    fig = px.line(history, x="as_of", y="fleet_availability_pct", markers=True,
                   labels={"fleet_availability_pct": "Fleet Availability (%)"})
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.line(history, x="as_of", y="total_energy_loss_wh", markers=True,
                   labels={"total_energy_loss_wh": "Cumulative energy loss (Wh)"})
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Full KPI table")
st.dataframe(kpi_by_string.rename(columns=labels), use_container_width=True, height=320)
