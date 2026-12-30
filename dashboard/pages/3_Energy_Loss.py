import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import data_loader as dl
from utils import ui

ui.setup_page("Energy Loss")
ui.header("Energy Loss", "Phase 8 KPI Engine — fault-induced production loss vs. fleet-median baseline")

key = dl.cache_key()
kpi_by_string = dl.load_kpi_by_string(key)
fault_log = dl.load_fault_log(key)
registry = dl.load_string_registry(key)
fleet_kpi = dl.load_fleet_kpi(key)

merged = kpi_by_string.merge(registry[["string_id", "inverter_id"]], on="string_id", how="left")
merged = merged.sort_values("energy_loss_wh", ascending=False)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total energy generated", f"{fleet_kpi['total_energy_kwh']:.1f} kWh")
c2.metric("Total energy lost", f"{fleet_kpi['total_energy_loss_wh']:.0f} Wh")
loss_pct = fleet_kpi["total_energy_loss_wh"] / 1000.0 / max(fleet_kpi["total_energy_kwh"], 1e-9) * 100
c3.metric("Loss as % of generation", f"{loss_pct:.2f}%")
worst = merged.iloc[0]
c4.metric("Worst offender", worst["string_id"], f"{worst['energy_loss_wh']:.0f} Wh")

st.caption(
    "Energy loss = Σ max(0, (fleet-median P_norm − string P_norm) × P_rated × Δt) during confirmed "
    "fault windows. On a cloudy day the fleet median is itself depressed, so this understates true loss "
    "(see Known Limitation #3 in the project handoff)."
)

st.divider()

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Energy loss by string")
    fig = px.bar(merged, x="string_id", y="energy_loss_wh", color="inverter_id",
                 labels={"energy_loss_wh": "Energy loss (Wh)", "string_id": "String"})
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Loss share by inverter")
    by_inv = merged.groupby("inverter_id")["energy_loss_wh"].sum().reset_index()
    fig2 = px.pie(by_inv, names="inverter_id", values="energy_loss_wh", hole=0.45)
    fig2.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)

st.divider()
st.subheader("Cumulative energy loss over the day")
if not fault_log.empty:
    fl = fault_log.dropna(subset=["closed_at"]).sort_values("closed_at").copy()
    fl["cumulative_wh"] = fl["energy_loss_wh"].cumsum()
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=fl["closed_at"], y=fl["cumulative_wh"], mode="lines+markers",
                               fill="tozeroy", line=dict(color="#d62728")))
    fig3.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Cumulative Wh lost")
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("No closed fault events with recorded energy loss yet.")

st.divider()
st.subheader("Specific yield vs. energy loss (per string)")
fig4 = px.scatter(merged, x="specific_yield_kwh_kwp", y="energy_loss_wh", size="n_fault_events",
                   color="availability_pct", text="string_id", color_continuous_scale="RdYlGn",
                   labels={"specific_yield_kwh_kwp": "Specific yield (kWh/kWp)", "energy_loss_wh": "Energy loss (Wh)"})
fig4.update_traces(textposition="top center")
fig4.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig4, use_container_width=True)

with st.expander("Fault event log (energy loss detail)"):
    st.dataframe(fault_log.sort_values("energy_loss_wh", ascending=False), use_container_width=True, height=300)
