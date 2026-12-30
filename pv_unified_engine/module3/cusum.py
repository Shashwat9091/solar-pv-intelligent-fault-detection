"""
Module 3 — CUSUM (Cumulative Sum Control Chart).

Online, causal, per-string. Detects a *shift in the mean* of P_norm
faster than NPDFD's persistence gate, because it starts accumulating
evidence from the very first deviant reading rather than requiring W
consecutive threshold breaches.

Two one-sided CUSUM statistics maintained per string:

  Lower CUSUM (detects drops — hardware failure):
    C_t^− = max(0,  C_{t−1}^− + (µ0 − x_t) − k)
    Alarm if C_t^− > h

  Upper CUSUM (detects rises — reconnection / recovery):
    C_t^+ = max(0,  C_{t−1}^+ + (x_t − µ0) − k)
    Used to auto-close a fault ticket when a string recovers.

Parameters:
    µ0 : in-control mean (healthy P_norm ≈ 1.0)
    k  : allowable slack — half the minimum detectable shift.
         k = 0.07 → sensitive to a 14% sustained output drop.
    h  : decision threshold. Tune via ARL analysis or empirical F1.
"""

from __future__ import annotations

from typing import Dict, Tuple

from ..config import Module3Config


class StringCUSUMState:
    __slots__ = ("c_lower", "c_upper")

    def __init__(self):
        self.c_lower: float = 0.0   # evidence of a drop
        self.c_upper: float = 0.0   # evidence of a recovery


class CUSUMDetector:
    def __init__(self, config: Module3Config):
        self.cfg    = config
        self._states: Dict[str, StringCUSUMState] = {}

    def _state(self, sid: str) -> StringCUSUMState:
        if sid not in self._states:
            self._states[sid] = StringCUSUMState()
        return self._states[sid]

    def process(
        self, features: Dict[str, dict]
    ) -> Dict[str, Tuple[bool, bool, float, float]]:
        """
        Run one CUSUM update for every Analog string.

        Returns:
            {string_id: (lower_alarm, upper_alarm, c_lower, c_upper)}
            lower_alarm  → True if C_t^− > h  (onset of degradation)
            upper_alarm  → True if C_t^+ > h  (recovery detected)
        """
        results: Dict[str, Tuple[bool, bool, float, float]] = {}

        for sid, f in features.items():
            if f.get("inverter_type") == "Status":
                results[sid] = (False, False, 0.0, 0.0)
                continue

            P_norm  = f.get("P_norm")
            quality = f.get("quality", "ok")

            st = self._state(sid)

            # Gate CUSUM behind the same daylight floor used by the threshold
            # detector. At dawn P_norm rises from 0 toward 1.0 — the lower
            # CUSUM accumulates evidence of a "drop" that doesn't exist.
            # Only run the update once the string is clearly producing.
            daylight = (P_norm is not None and P_norm > 0.05)

            # Skip update on gap, missing value, or pre-dawn
            if P_norm is None or quality == "gap" or not daylight:
                results[sid] = (False, False, st.c_lower, st.c_upper)
                continue

            mu0 = self.cfg.cusum_mu0
            k   = self.cfg.cusum_k
            h   = self.cfg.cusum_h

            # Update statistics
            st.c_lower = max(0.0, st.c_lower + (mu0 - P_norm) - k)
            st.c_upper = max(0.0, st.c_upper + (P_norm - mu0) - k)

            lower_alarm = st.c_lower > h
            upper_alarm = st.c_upper > h

            # Reset on alarm if configured (prevents indefinite latching)
            if lower_alarm and self.cfg.cusum_reset_on_alarm:
                st.c_lower = 0.0
            if upper_alarm and self.cfg.cusum_reset_on_alarm:
                st.c_upper = 0.0

            results[sid] = (lower_alarm, upper_alarm, st.c_lower, st.c_upper)

        return results

    def reset(self, string_id: str) -> None:
        """Manually reset a string's CUSUM state (e.g., after maintenance)."""
        if string_id in self._states:
            st = self._states[string_id]
            st.c_lower = 0.0
            st.c_upper = 0.0
