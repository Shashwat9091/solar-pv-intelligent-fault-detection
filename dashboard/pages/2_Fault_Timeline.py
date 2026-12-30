import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import data_loader as dl
from utils import ui

ui.setup_page("Fault Timeline")
ui.header("Fault Timeline", "Phase 7 Event Analytics — discrete event lifecycle log")

key = dl.cache_key()
event_log = dl.load_event_log(key)
registry = dl.load_string_registry(key)

if event_log.empty:
    st.success("No events were detected during this simulated day.")
    st.stop()

all_types = sorted(event_log["event_type"].unique())
all_strings = sorted(registry["string_id"].unique())

c1, c2, c3 = st.columns([2, 2, 1])
with c1:
    type_filter = st.multiselect("Event type", all_types, default=all_types)
with c2:
    string_filter = st.multiselect("Affected string", all_strings, default=[])
with c3:
    min_duration = st.number_input("Min duration (min)", min_value=0.0, value=0.0, step=1.0)

df = event_log[event_log["event_type"].isin(type_filter)]
if string_filter:
    df = df[df["affected_strings"].apply(lambda s: any(x in s for x in string_filter))]
df = df[df["duration_min"].fillna(0) >= min_duration]

st.caption(f"{len(df)} of {len(event_log)} events match current filters.")

# ---------------------------------------------------------------- Gantt
plot_df = df.copy()
plot_df["end_display"] = plot_df["closed_at"].fillna(plot_df["opened_at"] + pd.Timedelta(minutes=1))
plot_df["label"] = plot_df.apply(
    lambda r: f"{r['event_type']} ({', '.join(r['affected_strings'][:3])}{'…' if len(r['affected_strings']) > 3 else ''})",
    axis=1,
)

if not plot_df.empty:
    fig = px.timeline(
        plot_df, x_start="opened_at", x_end="end_display", y="event_type",
        color="event_type", color_discrete_map=dl.EVENT_COLORS,
        hover_data={"label": True, "n_affected_strings": True, "duration_min": True,
                    "event_type": False},
    )
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No events match the current filters.")

st.divider()
col1, col2 = st.columns(2)
with col1:
    st.subheader("Event count by type")
    event_counts = event_log["event_type"].value_counts().rename_axis("Event type").reset_index(name="Count")
    st.plotly_chart(px.bar(event_counts, x="Event type", y="Count"), width="stretch")
with col2:
    st.subheader("Duration distribution by type (min)")
    fig2 = px.box(event_log, x="event_type", y="duration_min", color="event_type",
                  color_discrete_map=dl.EVENT_COLORS, points="all")
    fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()
st.subheader("Event log")
show_cols = ["event_id", "event_type", "opened_at", "closed_at", "duration_min",
             "n_affected_strings", "affected_strings", "affected_inverters",
             "confirmed", "is_open", "description"]
st.dataframe(df[show_cols].sort_values("opened_at", ascending=False), use_container_width=True, height=380)
