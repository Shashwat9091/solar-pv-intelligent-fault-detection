"""
Module 1 — Watchdog Timer.

Tracks the last-seen timestamp per string. On every cycle:
  - If a string's reading is missing entirely → attempt AR imputation
    for short gaps (≤ max_gap_factor × nominal_cycle_s).
  - If the gap is too large → mark as DATA_GAP; do not impute.
  - For MNAR protection: a string that goes missing because it faulted
    should NOT have its last-known good value forward-filled indefinitely.
    The gap threshold enforces this — after max_gap_factor cycles the
    gap is declared unrecoverable and the DATA_GAP flag is propagated
    to Module 3, which treats it as a potential fault signal.
"""

from __future__ import annotations

import datetime as dt
from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np

from ..config import Module1Config


class StringWatchdog:
    """Per-string watchdog state."""
    __slots__ = ("last_ts", "history", "consecutive_gaps")

    def __init__(self, ar_order: int):
        self.last_ts: Optional[dt.datetime] = None
        # Ring buffer of (timestamp, value) for AR imputation.
        self.history: deque = deque(maxlen=ar_order + 4)
        self.consecutive_gaps: int = 0


class Watchdog:
    def __init__(self, config: Module1Config):
        self.cfg = config
        self._states: Dict[str, StringWatchdog] = {}

    def _state(self, sid: str) -> StringWatchdog:
        if sid not in self._states:
            self._states[sid] = StringWatchdog(self.cfg.ar_order)
        return self._states[sid]

    def process(
        self,
        timestamp: dt.datetime,
        readings: Dict[str, dict],
        all_string_ids: list,
    ) -> Tuple[Dict[str, dict], Dict[str, str]]:
        """
        Check every expected string against the incoming readings.

        Returns:
            filled_readings : readings dict with gaps filled where possible
            quality_flags   : {string_id: "ok"|"imputed"|"gap"}
        """
        filled   = dict(readings)
        quality: Dict[str, str] = {}

        for sid in all_string_ids:
            st = self._state(sid)

            if sid in readings:
                # String reported — update history
                val = readings[sid]
                # Use power as the AR target (V × I). If either is None, skip.
                v, i = val.get("voltage"), val.get("current")
                if v is not None and i is not None:
                    st.history.append((timestamp, v * i))
                st.last_ts = timestamp
                st.consecutive_gaps = 0
                quality[sid] = "ok"

            else:
                # String missing this cycle
                gap_s = (
                    (timestamp - st.last_ts).total_seconds()
                    if st.last_ts else float("inf")
                )
                threshold_s = self.cfg.max_gap_factor * self.cfg.nominal_cycle_s

                if gap_s <= threshold_s and len(st.history) >= self.cfg.ar_order:
                    # Short gap — try AR imputation
                    imputed_p = self._ar_impute(st.history, self.cfg.ar_order)
                    if imputed_p is not None and imputed_p > 0:
                        # Back-fill voltage from last known, infer current
                        last_v = st.history[-1][1] / max(
                            [h[1] for h in st.history if h[1] > 0][-1], 1e-3
                        ) if st.history else None
                        # Simple approach: hold last known V, impute I from P/V
                        last_vi = self._last_vi(readings, sid)
                        if last_vi:
                            lv, li = last_vi
                            imp_i = imputed_p / lv if lv > 0 else li
                            filled[sid] = {"voltage": lv, "current": max(imp_i, 0.0)}
                            quality[sid] = "imputed"
                        else:
                            quality[sid] = "gap"
                    else:
                        quality[sid] = "gap"
                else:
                    quality[sid] = "gap"

                st.consecutive_gaps += 1

        return filled, quality

    def _ar_impute(self, history: deque, order: int) -> Optional[float]:
        """
        Simple AR(p) imputation: fit coefficients on the last `order`
        values via least-squares, predict the next value.
        """
        vals = [v for _, v in history]
        if len(vals) < order + 1:
            return None
        y = np.array(vals[order:])
        X = np.column_stack([vals[i: i + len(y)] for i in range(order)])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            last = np.array(vals[-order:])
            return float(np.dot(coeffs, last))
        except Exception:
            return float(vals[-1])  # fallback: last known value

    def _last_vi(self, readings: Dict[str, dict], sid: str) -> Optional[Tuple[float, float]]:
        """Return last known (voltage, current) from the current cycle for the fleet."""
        # Use any string's voltage as a proxy for the missing string's voltage
        # (strings on the same inverter share a similar Voc regime).
        for other_sid, val in readings.items():
            v, i = val.get("voltage"), val.get("current")
            if v and i:
                return v, i
        return None
