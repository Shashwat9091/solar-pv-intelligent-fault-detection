"""
Fault Tracker — per-string fault lifecycle management.

Tracks every discrete fault event from the moment it opens
(first CONFIRMED_FAULT or FAST_FAULT cycle) to the moment it
closes (string returns to NORMAL for at least min_recovery_gap_cycles
consecutive cycles). This lifecycle record is the foundation for
all six KPI computations downstream.

Key design decisions:

  Fault open  : first cycle whose alarm_level is in fault_alarm_levels.
  Fault close : min_recovery_gap_cycles consecutive non-fault cycles
                after the last fault cycle. This prevents a brief
                single-cycle recovery from splitting one real fault
                event into two, which would artificially inflate
                fault count and deflate MTBF/MTTR.

  Energy loss : accumulated cycle-by-cycle inside the fault window as:
                  loss_wh += (P_expected_w - P_actual_w) × (cycle_s / 3600)
                where P_expected_w = fleet_p_ref × P_rated_str
                      P_actual_w   = P_norm × P_rated_str
                A negative loss (string somehow outperforming baseline
                during a flagged fault) is clamped to zero.

  MTTR clock  : starts when the fault opens, stops when it closes.
                In a real plant this would be the maintenance ticket
                duration. Here it is the detection-to-recovery window,
                which is the best proxy available without a CMMS.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import EvaluationConfig


@dataclass
class FaultEvent:
    """One discrete fault event on one string."""
    string_id:      str
    opened_at:      dt.datetime
    closed_at:      Optional[dt.datetime] = None   # None = still open
    fault_type:     str = ""                        # alarm level that triggered
    duration_min:   float = 0.0                     # updated on close
    energy_loss_wh: float = 0.0                     # accumulated during fault
    n_fault_cycles: int   = 0                       # cycles spent in fault state

    @property
    def is_open(self) -> bool:
        return self.closed_at is None

    @property
    def duration_seconds(self) -> float:
        return self.duration_min * 60.0

    def close(self, closed_at: dt.datetime) -> None:
        self.closed_at   = closed_at
        self.duration_min = (closed_at - self.opened_at).total_seconds() / 60.0


class StringFaultState:
    """Mutable per-string tracking state."""

    __slots__ = (
        "events", "current_event",
        "recovery_counter", "total_operating_cycles",
        "total_fault_cycles",
    )

    def __init__(self):
        self.events:                List[FaultEvent] = []
        self.current_event:         Optional[FaultEvent] = None
        self.recovery_counter:      int = 0   # consecutive non-fault cycles
        self.total_operating_cycles: int = 0  # cycles where string was active
        self.total_fault_cycles:     int = 0  # cycles spent in any fault state


class FaultTracker:
    def __init__(self, config: EvaluationConfig):
        self.cfg    = config
        self._states: Dict[str, StringFaultState] = {}

    def _state(self, sid: str) -> StringFaultState:
        if sid not in self._states:
            self._states[sid] = StringFaultState()
        return self._states[sid]

    def update(
        self,
        timestamp:    dt.datetime,
        string_id:    str,
        alarm_level:  str,
        P_norm:       Optional[float],
        P_rated_w:    Optional[float],
        fleet_p_ref:  Optional[float],
        data_quality: str,
    ) -> None:
        """
        Ingest one cycle's decision for one string and update the
        fault lifecycle accordingly.
        """
        st          = self._state(string_id)
        is_fault    = alarm_level in self.cfg.fault_alarm_levels
        is_gap      = data_quality == "gap"
        cycle_h     = self.cfg.cycle_seconds / 3600.0

        # Operating cycle counter (exclude data gaps — we can't claim
        # the plant was operating during periods we have no data for).
        if not is_gap:
            st.total_operating_cycles += 1

        # ── Fault open logic ─────────────────────────────────────────
        if is_fault and not is_gap:
            st.total_fault_cycles += 1
            st.recovery_counter    = 0

            if st.current_event is None:
                # New fault event begins
                st.current_event = FaultEvent(
                    string_id=string_id,
                    opened_at=timestamp,
                    fault_type=alarm_level,
                )
                st.events.append(st.current_event)

            # Accumulate energy loss inside the fault window
            ev = st.current_event
            ev.n_fault_cycles += 1
            if (P_norm is not None and P_rated_w and
                    fleet_p_ref is not None and fleet_p_ref > 0):
                P_expected_w  = fleet_p_ref * P_rated_w
                P_actual_w    = P_norm      * P_rated_w
                loss_this_cycle = max(0.0, (P_expected_w - P_actual_w) * cycle_h)
                ev.energy_loss_wh += loss_this_cycle

        # ── Fault close logic ─────────────────────────────────────────
        else:
            if st.current_event is not None:
                st.recovery_counter += 1
                if st.recovery_counter >= self.cfg.min_recovery_gap_cycles:
                    # Sustained recovery — close the event
                    close_ts = timestamp - dt.timedelta(
                        seconds=(self.cfg.min_recovery_gap_cycles - 1)
                        * self.cfg.cycle_seconds
                    )
                    st.current_event.close(close_ts)
                    st.current_event  = None
                    st.recovery_counter = 0

    def get_events(self, string_id: str) -> List[FaultEvent]:
        return self._state(string_id).events

    def get_open_event(self, string_id: str) -> Optional[FaultEvent]:
        return self._state(string_id).current_event

    def all_string_ids(self) -> List[str]:
        return list(self._states.keys())

    def summary(self, string_id: str) -> dict:
        st     = self._state(string_id)
        events = st.events
        closed = [e for e in events if not e.is_open]
        return {
            "total_events":          len(events),
            "closed_events":         len(closed),
            "open_events":           len([e for e in events if e.is_open]),
            "total_fault_cycles":    st.total_fault_cycles,
            "total_operating_cycles": st.total_operating_cycles,
            "total_energy_loss_wh":  sum(e.energy_loss_wh for e in events),
            "total_downtime_min":    sum(e.duration_min for e in closed),
        }
