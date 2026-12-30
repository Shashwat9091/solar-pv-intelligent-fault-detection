"""
Event Tracker — stateful lifecycle management for all event types.

Responsibilities:
  1. Persistence gating  — a candidate must appear for N consecutive
     cycles before it becomes a confirmed EventRecord.
  2. Deduplication       — if the same event type and affected scope
     is already open, increment its counter rather than opening a
     duplicate record.
  3. Recovery detection  — after N consecutive clean cycles the event
     is closed; its duration and scope are finalised.
  4. Event log           — a flat list of all EventRecords (open and
     closed) available for export and dashboard rendering.

Deduplication key
-----------------
Two candidates are considered the same ongoing event if:
  - Same EventType
  - Affected string sets overlap by ≥ 50%
  (A partial overlap rule handles the case where a STRING_FAULT
   grows into a MULTIPLE_STRING as adjacent strings are affected
   over successive cycles — the tracker upgrades the existing record
   rather than opening a new one.)
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Dict, List, Optional, Set

from .config import EventConfig
from .event_classifier import _Candidate
from .event_schema import EventRecord, EventType, EVENT_DESCRIPTION, CycleEventOutput


_PERSISTENCE_MAP: Dict[EventType, str] = {
    EventType.STRING_FAULT:    "string_fault_persistence",
    EventType.MULTIPLE_STRING: "multi_string_persistence",
    EventType.INVERTER_TRIP:   "inverter_trip_persistence",
    EventType.GRID_FAILURE:    "grid_failure_persistence",
    EventType.RECONNECTION:    "reconnection_persistence",
}

_RECOVERY_MAP: Dict[EventType, str] = {
    EventType.STRING_FAULT:    "recovery_gap_cycles",
    EventType.MULTIPLE_STRING: "recovery_gap_cycles",
    EventType.INVERTER_TRIP:   "recovery_gap_cycles",
    EventType.GRID_FAILURE:    "recovery_gap_cycles",
    EventType.RECONNECTION:    "recovery_gap_cycles",
}


class _OpenRecord:
    """Internal wrapper tracking a candidate-in-progress."""
    __slots__ = ("record", "persistence_counter", "recovery_counter",
                 "last_seen_cycle")

    def __init__(self, record: EventRecord):
        self.record              = record
        self.persistence_counter = 0
        self.recovery_counter    = 0
        self.last_seen_cycle     = 0


def _overlap_fraction(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(len(sa | sb), 1)


class EventTracker:
    def __init__(self, config: EventConfig):
        self.cfg        = config
        self._open:     List[_OpenRecord] = []
        self._log:      List[EventRecord] = []
        self._cycle_n:  int = 0

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------

    def update(
        self,
        timestamp:       dt.datetime,
        candidates:      List[_Candidate],
        n_active_thea:   int,
        fleet_fraction:  float,
        cloud_suppressed: bool,
    ) -> CycleEventOutput:
        """
        Ingest candidates from EventClassifier for one cycle.
        Returns CycleEventOutput with new/active/closed events.
        """
        self._cycle_n += 1
        cycle = self._cycle_n

        # Mark which open records were matched this cycle
        matched_open: Set[int] = set()

        new_confirmed:   List[EventRecord] = []
        still_open_recs: List[EventRecord] = []

        # ── Match candidates to existing open records ─────────────────
        for cand in candidates:
            best_idx: Optional[int] = None
            best_overlap = 0.5        # minimum overlap to count as a match

            for i, orec in enumerate(self._open):
                if orec.record.event_type != cand.event_type:
                    continue
                ov = _overlap_fraction(
                    orec.record.affected_strings, cand.affected_strings
                )
                if ov > best_overlap:
                    best_overlap = ov
                    best_idx     = i

            if best_idx is not None:
                # Existing record — update and increment persistence
                orec = self._open[best_idx]
                orec.persistence_counter += 1
                orec.recovery_counter     = 0
                orec.last_seen_cycle      = cycle
                orec.record.peak_fleet_fraction = max(
                    orec.record.peak_fleet_fraction, cand.fleet_fraction
                )
                orec.record.mean_delta_p = cand.mean_delta_p
                # Upgrade affected scope if it has grown
                new_set = sorted(
                    set(orec.record.affected_strings) | set(cand.affected_strings)
                )
                orec.record.affected_strings  = new_set
                orec.record.n_affected_strings = len(new_set)
                matched_open.add(best_idx)

                # Check if persistence gate just passed
                req = getattr(self.cfg, _PERSISTENCE_MAP[cand.event_type])
                if not orec.record.confirmed and orec.persistence_counter >= req:
                    orec.record.confirmed = True
                    new_confirmed.append(orec.record)

                if orec.record.confirmed:
                    orec.record.n_confirmed_cycles += 1

            else:
                # New candidate — open a record
                rec = self._make_record(timestamp, cand)
                orec = _OpenRecord(rec)
                orec.persistence_counter = 1
                orec.last_seen_cycle     = cycle
                self._open.append(orec)
                matched_open.add(len(self._open) - 1)
                self._log.append(rec)

                # Immediately confirm if persistence requirement is 1
                req = getattr(self.cfg, _PERSISTENCE_MAP[cand.event_type])
                if req <= 1:
                    rec.confirmed = True
                    new_confirmed.append(rec)

        # ── Increment recovery counter for unmatched open records ─────
        closed_this_cycle: List[EventRecord] = []
        surviving: List[_OpenRecord] = []

        for i, orec in enumerate(self._open):
            if i not in matched_open:
                orec.recovery_counter += 1
                req_recovery = getattr(self.cfg, "recovery_gap_cycles")
                if orec.recovery_counter >= req_recovery:
                    # Close: backtrack timestamp by recovery gap
                    close_ts = timestamp - dt.timedelta(
                        seconds=(req_recovery - 1) * self.cfg.cycle_seconds
                    )
                    orec.record.close(close_ts)
                    closed_this_cycle.append(orec.record)
                    continue   # do not add to surviving
            surviving.append(orec)

        self._open = surviving

        active = [o.record for o in self._open if o.record.confirmed]

        return CycleEventOutput(
            timestamp=timestamp,
            new_events=new_confirmed,
            active_events=active,
            closed_events=closed_this_cycle,
            n_flagged_strings=0,         # caller fills this
            fleet_fraction=fleet_fraction,
            cloud_suppressed=cloud_suppressed,
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def event_log(self) -> List[EventRecord]:
        """All events (open and closed) in chronological order."""
        return list(self._log)

    def open_events(self) -> List[EventRecord]:
        return [o.record for o in self._open if o.record.confirmed]

    def all_open_unconfirmed(self) -> List[EventRecord]:
        return [o.record for o in self._open if not o.record.confirmed]

    def reset(self) -> None:
        self._open.clear()
        self._log.clear()
        self._cycle_n = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_record(self, timestamp: dt.datetime, cand: _Candidate) -> EventRecord:
        scope = (cand.affected_strings[0]
                 if len(cand.affected_strings) == 1
                 else f"{len(cand.affected_strings)}strings")
        eid   = f"{cand.event_type.value}_{scope}_{timestamp.strftime('%H%M%S')}"
        return EventRecord(
            event_id=eid,
            event_type=cand.event_type,
            opened_at=timestamp,
            affected_strings=sorted(cand.affected_strings),
            affected_inverters=sorted(cand.affected_inverters),
            peak_fleet_fraction=cand.fleet_fraction,
            n_affected_strings=len(cand.affected_strings),
            mean_delta_p=cand.mean_delta_p,
            description=EVENT_DESCRIPTION.get(cand.event_type, ""),
            confirmed=False,
        )
