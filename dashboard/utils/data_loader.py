"""
Shared data-loading helpers for the Phase 10 dashboard.

All analytics come from the real Phase 6/7/8/9 modules, run once by
pipeline/run_pipeline.py. This module only reads the resulting files
and does light reshaping for plotting -- no fault-detection logic
lives here.
"""
from __future__ import annotations

from ast import literal_eval
import json
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(HERE, "pipeline", "output")

ALARM_ORDER = ["DATA_GAP", "NORMAL", "CLOUD_EVENT", "RISK_FLAG", "FAST_FAULT", "CONFIRMED_FAULT"]
ALARM_COLORS = {
    "CONFIRMED_FAULT": "#d62728",
    "FAST_FAULT":       "#ff7f0e",
    "RISK_FLAG":        "#f2c94c",
    "CLOUD_EVENT":      "#8ecae6",
    "NORMAL":           "#2ca02c",
    "DATA_GAP":         "#9e9e9e",
}
EVENT_COLORS = {
    "GRID_FAILURE":     "#d62728",
    "INVERTER_TRIP":    "#ff7f0e",
    "MULTIPLE_STRING":  "#f2c94c",
    "STRING_FAULT":     "#8e44ad",
    "RECONNECTION":     "#2ca02c",
}


def outputs_exist() -> bool:
    return os.path.exists(os.path.join(OUT_DIR, "run_meta.json"))


def run_pipeline(seed: int = 42) -> None:
    """Invoke the real pipeline (Phase 6/7/8/9 modules) fresh."""
    pipeline_dir = os.path.join(HERE, "pipeline")
    result = subprocess.run(
        [sys.executable, "run_pipeline.py"],
        cwd=pipeline_dir,
        capture_output=True,
        text=True,
        env={**os.environ, "PIPELINE_SEED": str(seed)},
    )
    if result.returncode != 0:
        raise RuntimeError(f"Pipeline run failed:\n{result.stderr}")


@st.cache_data(show_spinner=False)
def load_run_meta(_cache_key: float) -> dict:
    with open(os.path.join(OUT_DIR, "run_meta.json")) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_decisions(_cache_key: float) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(OUT_DIR, "decisions.parquet"))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["alarm_level"] = pd.Categorical(df["alarm_level"], categories=ALARM_ORDER, ordered=True)
    return df


@st.cache_data(show_spinner=False)
def load_summary(_cache_key: float) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(OUT_DIR, "cycle_summary.parquet"))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_kpi_by_string(_cache_key: float) -> pd.DataFrame:
    return pd.read_csv(os.path.join(OUT_DIR, "kpi_by_string.csv"))


@st.cache_data(show_spinner=False)
def load_fleet_kpi(_cache_key: float) -> dict:
    with open(os.path.join(OUT_DIR, "fleet_kpi.json")) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_event_log(_cache_key: float) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(OUT_DIR, "event_log.csv"))
    for col in ("opened_at", "closed_at"):
        df[col] = pd.to_datetime(df[col])
    for col in ("affected_strings", "affected_inverters"):
        df[col] = df[col].apply(_parse_identifier_list)
    return df


def _parse_identifier_list(value) -> list[str]:
    """Read serialized identifier lists without evaluating executable code."""
    if value is None or (not isinstance(value, (list, tuple, str)) and pd.isna(value)):
        return []
    parsed = literal_eval(value) if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)) or not all(isinstance(x, str) for x in parsed):
        raise ValueError("Expected a list of string identifiers in the event log")
    return list(parsed)


@st.cache_data(show_spinner=False)
def load_fault_log(_cache_key: float) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(OUT_DIR, "fault_log.csv"))
    for col in ("opened_at", "closed_at"):
        df[col] = pd.to_datetime(df[col])
    return df


@st.cache_data(show_spinner=False)
def load_kpi_history(_cache_key: float) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(OUT_DIR, "fleet_kpi_history.csv"))
    df["as_of"] = pd.to_datetime(df["as_of"])
    return df


@st.cache_data(show_spinner=False)
def load_ml_labels(_cache_key: float) -> pd.DataFrame:
    return pd.read_csv(os.path.join(OUT_DIR, "ml_labels.csv"))


@st.cache_data(show_spinner=False)
def load_ml_features(_cache_key: float) -> pd.DataFrame:
    return pd.read_csv(os.path.join(OUT_DIR, "ml_feature_matrix.csv"), index_col=0)


@st.cache_data(show_spinner=False)
def load_shap(_cache_key: float) -> pd.DataFrame:
    path = os.path.join(OUT_DIR, "shap_explanations.csv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_string_registry(_cache_key: float) -> pd.DataFrame:
    return pd.read_csv(os.path.join(HERE, "string_schedule.csv"))


def cache_key() -> float:
    """Mtime of run_meta.json -- changes whenever the pipeline is re-run,
    which busts all @st.cache_data reads above."""
    p = os.path.join(OUT_DIR, "run_meta.json")
    return os.path.getmtime(p) if os.path.exists(p) else 0.0
