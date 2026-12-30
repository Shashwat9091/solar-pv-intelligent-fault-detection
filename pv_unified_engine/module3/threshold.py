"""
Module 3 — Threshold Detector.

Simplest possible first-line filter. Catches gross, catastrophic
failures in one comparison per string per cycle. Zero latency —
no persistence window needed because a current reading below 1A
during confirmed daylight is unambiguously a hardware event, not
a measurement fluctuation.

Daylight gate is mandatory: every pre-dawn cycle would otherwise
fire a false alarm since irradiance (and thus current) is zero.
Gate logic: suppress checks when P_norm < p_norm_floor OR when
the fleet reference is None (irradiance below the Module 2 floor).
"""

from __future__ import annotations

from typing import Dict, Optional

from ..config import Module3Config


class ThresholdDetector:
    def __init__(self, config: Module3Config):
        self.cfg = config

    def check(self, features: Dict[str, dict]) -> Dict[str, bool]:
        """
        Returns {string_id: True} for every string that breaches the
        current floor threshold during confirmed daylight hours.
        """
        results: Dict[str, bool] = {}

        for sid, f in features.items():
            if f.get("inverter_type") == "Status":
                results[sid] = False
                continue

            I    = f.get("I_str")
            Pn   = f.get("P_norm")
            fref = f.get("fleet_p_ref")

            # Suppress if we can't confirm daylight
            daylight = (
                Pn is not None and Pn > self.cfg.p_norm_floor
                and fref is not None and fref > self.cfg.p_norm_floor
            )

            if not daylight:
                results[sid] = False
                continue

            results[sid] = I is not None and I < self.cfg.current_floor_a

        return results
