"""
Module 1 — Hampel Filter.

Dual-output design: for each string it simultaneously emits:
  (a) a cleaned value  → Module 2 analytics (outlier replaced with median)
  (b) a spike flag     → Module 3 fault detection (boolean, latched for
                         N consecutive spikes to become a fault signal)

This is not two separate computations. The flag and the cleaned value
come from the same single-pass O(k) window computation.

Why median-based (not Z-score):
  The sample median has a 50% breakdown point. Up to half the window
  can contain anomalies without the median moving outside the range of
  the clean values. Z-score's mean has a 0% breakdown point — a single
  outlier shifts it. This matters in a SCADA environment where
  communication spikes can cluster (e.g., a noisy RS-485 leg that
  produces bursts of errors rather than isolated glitches).
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np

from ..config import Module1Config


class StringHampel:
    """Per-string sliding-window Hampel state."""
    __slots__ = ("window",)

    def __init__(self, k: int):
        # Store raw P (V×I) values for the window computation.
        self.window: deque = deque(maxlen=2 * k + 1)


class HampelFilter:
    def __init__(self, config: Module1Config):
        self.cfg   = config
        self._states: Dict[str, StringHampel] = {}

    def _state(self, sid: str) -> StringHampel:
        if sid not in self._states:
            self._states[sid] = StringHampel(self.cfg.hampel_k)
        return self._states[sid]

    def process(
        self, readings: Dict[str, dict]
    ) -> Tuple[Dict[str, dict], Dict[str, bool]]:
        """
        Run the Hampel filter over all strings in the current cycle.

        Returns:
            cleaned_readings : readings with flagged values replaced by window median
            spike_flags      : {string_id: True} if this cycle is a spike
        """
        cleaned: Dict[str, dict]  = {}
        flags:   Dict[str, bool]  = {}

        for sid, val in readings.items():
            v, i = val.get("voltage"), val.get("current")
            if v is None or i is None:
                cleaned[sid] = val
                flags[sid]   = False
                continue

            P = v * i
            st = self._state(sid)
            st.window.append(P)

            window_arr = np.array(st.window, dtype=float)
            med  = float(np.median(window_arr))
            mad  = float(np.median(np.abs(window_arr - med)))
            scaled_mad = self.cfg.mad_scale * mad

            # Current value being assessed is the most recent one appended.
            x_t = P
            is_spike = scaled_mad > 0 and abs(x_t - med) > self.cfg.hampel_n * scaled_mad

            flags[sid] = bool(is_spike)

            if is_spike:
                # Replace the spike with the window median for downstream analytics.
                # Use the existing voltage, back-calculate a cleaned current.
                clean_i = med / v if v > 0 else i
                cleaned[sid] = {"voltage": v, "current": max(clean_i, 0.0)}
            else:
                cleaned[sid] = val

        return cleaned, flags
