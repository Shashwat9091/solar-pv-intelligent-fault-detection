"""
Event Schema — typed dataclasses for every event type and its lifecycle.

One EventRecord is created when an event is first confirmed and updated
until it closes. The event log is a flat list of EventRecords that can
be exported to CSV, pushed to InfluxDB, or rendered on a dashboard.

Event type hierarchy (used for priority resolution when multiple
conditions fire simultaneously in the same cycle):

  Priority 1 — GRID_FAILURE       (most severe, fleet-wide)
  Priority 2 — INVERTER_TRIP      (inverter-scope)
  Priority 3 — RECONNECTION       (recovery — informational but urgent)
  Priority 4 — MULTIPLE_STRING    (partial group fault)
  Priority 5 — STRING_FAULT       (single string, least severe)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import List, Optional, Set


class EventType(str, Enum):
    STRING_FAULT     = "STRING_FAULT"
    MULTIPLE_STRING  = "MULTIPLE_STRING"
    INVERTER_TRIP    = "INVERTER_TRIP"
    GRID_FAILURE     = "GRID_FAILURE"
    RECONNECTION     = "RECONNECTION"


EVENT_PRIORITY: dict = {
    EventType.GRID_FAILURE:      1,
    EventType.INVERTER_TRIP:     2,
    EventType.RECONNECTION:      3,
    EventType.MULTIPLE_STRING:   4,
    EventType.STRING_FAULT:      5,
}

# Human-readable descriptions for operator dashboards / reports
EVENT_DESCRIPTION: dict = {
    EventType.STRING_FAULT:    "Single string underperforming fleet median — "
                               "possible loose connector, bypass diode failure, "
                               "localised shading or cell degradation.",
    EventType.MULTIPLE_STRING: "Multiple strings simultaneously underperforming — "
                               "possible shared combiner box fault, partial "
                               "DC bus issue or common shading source.",
    EventType.INVERTER_TRIP:   "All strings on one inverter have dropped — "
                               "inverter AC/DC trip, internal protection "
                               "activation or communication loss.",
    EventType.GRID_FAILURE:    "Fleet-wide simultaneous drop across multiple "
                               "inverters — possible grid under-voltage, "
                               "frequency excursion or upstream breaker trip.",
    EventType.RECONNECTION:    "Simultaneous recovery across multiple strings — "
                               "grid restore, inverter restart or fault clearance.",
}


@dataclass
class EventRecord:
    """One discrete detected event."""

    event_id:        str               # unique: "{type}_{string_id_or_inv}_{ts}"
    event_type:      EventType
    opened_at:       dt.datetime
    closed_at:       Optional[dt.datetime] = None

    # Affected scope
    affected_strings:  List[str] = field(default_factory=list)
    affected_inverters: List[str] = field(default_factory=list)

    # Severity proxy: fraction of fleet affected at peak
    peak_fleet_fraction: float = 0.0

    # Counters
    n_affected_strings:  int = 0
    n_confirmed_cycles:  int = 0       # cycles spent in confirmed state
    persistence_counter: int = 0       # cycles accumulating before confirmation

    # State
    confirmed:  bool = False           # persistence gate satisfied
    is_open:    bool = True

    # Optional payload
    mean_delta_p:  Optional[float] = None
    description:   str = ""

    def close(self, closed_at: dt.datetime) -> None:
        self.closed_at = closed_at
        self.is_open   = False

    @property
    def duration_minutes(self) -> float:
        if self.closed_at:
            return (self.closed_at - self.opened_at).total_seconds() / 60.0
        return 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["event_type"]  = self.event_type.value
        d["opened_at"]   = self.opened_at.isoformat()
        d["closed_at"]   = self.closed_at.isoformat() if self.closed_at else None
        d["duration_min"] = round(self.duration_minutes, 1)
        return d


@dataclass
class CycleEventOutput:
    """Events active or newly confirmed in one polling cycle."""
    timestamp:         dt.datetime
    new_events:        List[EventRecord] = field(default_factory=list)
    active_events:     List[EventRecord] = field(default_factory=list)
    closed_events:     List[EventRecord] = field(default_factory=list)

    # Fleet context for this cycle
    n_flagged_strings:  int   = 0
    fleet_fraction:     float = 0.0
    cloud_suppressed:   bool  = False

    def has_active(self, event_type: EventType) -> bool:
        return any(e.event_type == event_type for e in self.active_events)

    def severity(self) -> str:
        """Highest-priority active event type label."""
        if not self.active_events:
            return "NORMAL"
        best = min(self.active_events,
                   key=lambda e: EVENT_PRIORITY[e.event_type])
        return best.event_type.value
