"""
Module 2 — Analytics.

Receives cleaned, gap-handled readings from Module 1 and produces
the full per-string feature vector consumed by Module 3.

Three sub-steps:
  1. Normalize: P_norm = P_str / P_rated_str (unequal-rating correction)
               PR_corr = PR / [1 + γ(T_mod − 25)]  (temperature correction)
  2. Fleet reference: P_ref(t) = median{P_norm_i(t)} across active strings
                     δ_i(t)   = P_ref(t) − P_norm_i(t)
  3. Per-string rolling stats: mean, median, std, MAD, CV, daily energy
"""

from __future__ import annotations

import datetime as dt
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import Module2Config
from ..string_registry import StringRegistry


def _mad(arr: np.ndarray, scale: float = 1.4826) -> float:
    if arr.size == 0:
        return 0.0
    med = float(np.median(arr))
    return scale * float(np.median(np.abs(arr - med)))


class StringAnalyticsState:
    __slots__ = ("window_p_norm", "daily_energy_wh", "current_day", "last_ts", "last_P")

    def __init__(self, window_size: int):
        self.window_p_norm: deque        = deque(maxlen=window_size)
        self.daily_energy_wh: float      = 0.0
        self.current_day: Optional[dt.date] = None
        self.last_ts: Optional[dt.datetime] = None
        self.last_P: Optional[float]     = None


class AnalyticsModule:
    def __init__(self, registry: StringRegistry, config: Module2Config):
        self.registry = registry
        self.cfg      = config
        self._states: Dict[str, StringAnalyticsState] = {}

    def _state(self, sid: str) -> StringAnalyticsState:
        if sid not in self._states:
            self._states[sid] = StringAnalyticsState(self.cfg.rolling_window)
        return self._states[sid]

    def process(
        self,
        timestamp: dt.datetime,
        cleaned_readings: Dict[str, dict],
        quality_flags: Dict[str, str],
        irradiance_wm2: Optional[float] = None,
        t_module_c: Optional[float]     = None,
    ) -> Dict[str, dict]:
        """
        Compute the full feature vector for every string.

        Returns a dict {string_id: feature_dict} ready for Module 3.
        """
        # --- Step 1: per-string raw + normalized ---
        p_norms: Dict[str, float] = {}
        raw: Dict[str, dict]      = {}

        irr_ok = (irradiance_wm2 is None or
                  self.cfg.irradiance_floor_wm2 is None or
                  irradiance_wm2 >= self.cfg.irradiance_floor_wm2)

        for sid, val in cleaned_readings.items():
            meta = self.registry.get(sid)
            if meta is None or meta.inverter_type != "Analog":
                continue
            v, i = val.get("voltage"), val.get("current")
            if v is None or i is None:
                continue
            P = v * i
            P_norm = (P / meta.p_rated_w) if meta.p_rated_w else None

            # Temperature-corrected PR (if module temp available)
            PR_corr = None
            if P_norm is not None and t_module_c is not None and meta.p_rated_w:
                PR_corr = P_norm / (1 + self.cfg.temp_coeff_gamma * (t_module_c - self.cfg.t_ref_c))

            raw[sid] = {
                "V_str": v, "I_str": i, "P_str": P,
                "P_rated": meta.p_rated_w,
                "P_norm": P_norm, "PR_corr": PR_corr,
                "quality": quality_flags.get(sid, "ok"),
            }
            if P_norm is not None and irr_ok:
                p_norms[sid] = P_norm

        # --- Step 2: cross-sectional fleet reference ---
        fleet_ref: Optional[float] = None
        fleet_std: Optional[float] = None
        if len(p_norms) >= self.cfg.min_active_strings:
            arr = np.array(list(p_norms.values()))
            fleet_ref = float(np.median(arr))
            fleet_std = float(np.std(arr))

        # --- Step 3: per-string derived + rolling stats ---
        features: Dict[str, dict] = {}

        for sid, base in raw.items():
            st     = self._state(sid)
            P_norm = base["P_norm"]
            P      = base["P_str"]
            v      = base["V_str"]
            quality = base["quality"]

            delta_P: Optional[float] = None
            if fleet_ref is not None and P_norm is not None:
                delta_P = fleet_ref - P_norm

            # Daily energy (trapezoidal) — skip if gap
            day = timestamp.date()
            if st.current_day is None:
                st.current_day = day
            elif day != st.current_day:
                st.daily_energy_wh = 0.0
                st.current_day     = day
                st.last_P = st.last_ts = None

            if (st.last_P is not None and st.last_ts is not None
                    and quality != "gap"):
                dt_h = (timestamp - st.last_ts).total_seconds() / 3600.0
                st.daily_energy_wh += 0.5 * (st.last_P + P) * dt_h

            st.last_P  = P
            st.last_ts = timestamp

            # Rolling window on P_norm
            if P_norm is not None:
                st.window_p_norm.append(P_norm)
            w = np.array(st.window_p_norm, dtype=float)
            n = len(w)

            stat_mean = stat_med = stat_std = stat_mad = cv = None
            if n >= 2:
                stat_mean = float(np.mean(w))
                stat_med  = float(np.median(w))
                stat_std  = float(np.std(w))
                stat_mad  = _mad(w)
                cv = stat_std / stat_mean if stat_mean != 0 else None

            features[sid] = {
                **base,
                "delta_P":          delta_P,
                "fleet_p_ref":      fleet_ref,
                "fleet_p_std":      fleet_std,
                "energy_today_wh":  st.daily_energy_wh,
                "P_var_std":        stat_std,
                "P_var_cv":         cv,
                "stat_mean":        stat_mean,
                "stat_median":      stat_med,
                "stat_std":         stat_std,
                "stat_mad":         stat_mad,
                "window_n":         n,
                "irr_wm2":          irradiance_wm2,
                "t_module_c":       t_module_c,
            }

        # Status strings — pass through binary status only
        for sid in self.registry.delta_ids():
            if sid in cleaned_readings:
                features[sid] = {
                    "inverter_type": "Status",
                    "quality": quality_flags.get(sid, "ok"),
                    "status_on": cleaned_readings[sid].get("status_on"),
                }

        return features
