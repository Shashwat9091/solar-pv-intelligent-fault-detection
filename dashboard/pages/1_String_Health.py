import os
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import data_loader as dl
from utils import ui

ui.setup_page("String Health")
ui.header("String Health", "Per-string drill-down · Module 2 analytics + Module 3 detector signals")

key = dl.cache_key()
decisions = dl.load_decisions(key)
registry = dl.load_string_registry(key)
kpi_by_string = dl.load_kpi_by_string(key)
ml_labels = dl.load_ml_labels(key)

thea_ids = sorted(registry[registry["inverter_type"] == "Analog"]["string_id"].tolist())

col_sel, col_info = st.columns([1, 3])
with col_sel:
    sid = st.selectbox("Select string", thea_ids)

meta = registry[registry["string_id"] == sid].iloc[0]
df = decisions[decisions["string_id"] == sid].sort_values("timestamp")
current = df.iloc[-1]

with col_info:
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Inverter", meta["inverter_id"])
    b2.metric("Rated Power", f"{meta['p_rated_w']:.0f} W")
    b3.markdown(f"**Current status**<br>{ui.alarm_badge(current['alarm_level'])}", unsafe_allow_html=True)
    row = kpi_by_string[kpi_by_string["string_id"] == sid]
    avail = row["availability_pct"].iloc[0] if not row.empty else None
    b4.metric("Availability today", f"{avail:.1f}%" if avail is not None else "—")

st.info(f"**Latest explanation:** {current['explanation']}")

ml_row = ml_labels[ml_labels["string_id"] == sid]
if not ml_row.empty:
    r = ml_row.iloc[0]
    st.caption(f"ML cluster labels — K-Means: **{r['kmeans_label']}**  ·  DBSCAN: **{r['dbscan_label']}**  ·  "
               f"Phase 6 ground truth fault: **{r['phase6_fault']}**")

st.divider()

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                     row_heights=[0.4, 0.3, 0.3],
                     subplot_titles=("P_norm vs. fleet deviation (δ_P)", "CUSUM score", "Alarm level"))

fig.add_trace(go.Scatter(x=df["timestamp"], y=df["P_norm"], name="P_norm", line=dict(color="#2ca02c")), row=1, col=1)
fig.add_trace(go.Scatter(x=df["timestamp"], y=df["delta_P"], name="delta_P", line=dict(color="#d62728", dash="dot")), row=1, col=1)
fig.add_hline(y=0.15, line=dict(color="gray", dash="dash", width=1), row=1, col=1, annotation_text="NPDFD θ")

fig.add_trace(go.Scatter(x=df["timestamp"], y=df["cusum_score"], name="CUSUM", line=dict(color="#9467bd")), row=2, col=1)
fig.add_hline(y=8.0, line=dict(color="gray", dash="dash", width=1), row=2, col=1, annotation_text="h=8.0")

num_map = {lvl: i for i, lvl in enumerate(dl.ALARM_ORDER)}
fig.add_trace(go.Scatter(
    x=df["timestamp"], y=df["alarm_level"].map(num_map),
    mode="markers", marker=dict(size=5, color=df["alarm_level"].map(dl.ALARM_COLORS)),
    name="Alarm level",
), row=3, col=1)
fig.update_yaxes(tickvals=list(num_map.values()), ticktext=dl.ALARM_ORDER, row=3, col=1)

fig.update_layout(height=700, margin=dict(l=10, r=10, t=40, b=10), showlegend=True,
                   legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Data quality this string")
dq_counts = df["data_quality"].value_counts()
st.plotly_chart(
    go.Figure(go.Bar(x=dq_counts.index.tolist(), y=dq_counts.tolist()))
    .update_layout(xaxis_title="Data quality", yaxis_title="Samples"),
    width="stretch",
)

with st.expander("Raw decision records for this string"):
    st.dataframe(
        df[["timestamp", "alarm_level", "P_norm", "delta_P", "cusum_score", "if_score",
            "npdfd_counter", "data_quality", "explanation"]],
        use_container_width=True, height=300,
    )
