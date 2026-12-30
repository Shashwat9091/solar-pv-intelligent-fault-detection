"""
Module 3 — NPDFD (Non-Parametric Dynamic Fault Detection).

The primary fault detection engine. Four components:

  A. Deviation check    — δ_i(t) = P_ref(t) − P_norm_i(t) > θ
                          → string is a fault candidate this cycle.

  B. Transient filter   — if > τ_fleet fraction of active strings are
                          simultaneously fault candidates → cloud event,
                          suppress ALL candidates this cycle.
                          This is the mechanism that kills cloud false alarms.

  C. Persistence gate   — require W consecutive un-suppressed fault-candidate
                          cycles before raising CONFIRMED_FAULT.
                          W minutes of persistence = hardware fault.
                          A cloud that clears inside W minutes never confirms.

  D. Daylight gate      — fleet_p_ref must be available and above the
                          irradiance floor before any of the above runs.
                          Prevents ratio-metric noise at dawn/dusk.

The cloud suppression decision is returned alongside the per-string
decisions so Module 3's alarm aggregator can log it as a CloudEvent.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, Optional, Tuple

from ..config import Module3Config
from ..output_schema import CloudEvent


class StringNPDFDState:
    __slots__ = ("counter",)

    def __init__(self):
        # Number of consecutive un-suppressed fault-candidate cycles.
        # Reset to zero whenever the string is clean OR a cloud event
        # suppresses the cycle.
        self.counter: int = 0


class NPDFDEngine:
    def __init__(self, config: Module3Config):
        self.cfg    = config
        self._states: Dict[str, StringNPDFDState] = {}

    def _state(self, sid: str) -> StringNPDFDState:
        if sid not in self._states:
            self._states[sid] = StringNPDFDState()
        return self._states[sid]

    def process(
        self,
        timestamp: dt.datetime,
        features: Dict[str, dict],
    ) -> Tuple[Dict[str, Tuple[bool, int]], Optional[CloudEvent]]:
        """
        Run one cycle of NPDFD across the fleet.

        Returns:
            decisions    : {string_id: (confirmed_fault: bool, counter: int)}
            cloud_event  : CloudEvent if transient filter fired, else None
        """
        # --- A. Deviation check ---
        thea_ids  = [sid for sid, f in features.items() if f.get("inverter_type") != "Status"]
        fleet_ref = next(
            (f.get("fleet_p_ref") for f in features.values() if f.get("fleet_p_ref") is not None),
            None
        )

        # Cannot run NPDFD without a reliable fleet reference
        if fleet_ref is None or fleet_ref <= self.cfg.p_norm_floor:
            for sid in thea_ids:
                self._state(sid).counter = 0
            return {sid: (False, 0) for sid in thea_ids}, None

        # Identify fault candidates this cycle
        candidates: Dict[str, bool] = {}
        for sid in thea_ids:
            f      = features[sid]
            delta  = f.get("delta_P")
            quality = f.get("quality", "ok")
            if delta is None or quality == "gap":
                candidates[sid] = False
            else:
                candidates[sid] = delta > self.cfg.npdfd_theta

        # --- B. Transient filter ---
        n_active    = len(thea_ids)
        n_flagged   = sum(candidates.values())
        frac        = n_flagged / n_active if n_active > 0 else 0.0
        cloud_event = None

        if frac >= self.cfg.npdfd_tau_fleet and n_flagged > 1:
            # Fleet-wide simultaneous dip → weather transient
            # Reset ALL persistence counters (a cloud interval doesn't
            # count toward fault persistence, but it also resets progress
            # to prevent a pre-existing degraded string from accumulating
            # false persistence during a cloud shadow).
            for sid in thea_ids:
                self._state(sid).counter = 0

            cloud_event = CloudEvent(
                timestamp=timestamp,
                fraction_flagged=frac,
                n_strings=n_active,
            )
            return {sid: (False, 0) for sid in thea_ids}, cloud_event

        # --- C. Persistence gate ---
        decisions: Dict[str, Tuple[bool, int]] = {}
        for sid in thea_ids:
            st = self._state(sid)
            if candidates[sid]:
                st.counter += 1
            else:
                st.counter = 0
            confirmed = st.counter >= self.cfg.npdfd_persistence_w
            decisions[sid] = (confirmed, st.counter)

        return decisions, cloud_event
