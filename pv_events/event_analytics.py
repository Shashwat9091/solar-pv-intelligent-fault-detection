"""
EventAnalyticsModule — Phase 7 public entry point.

Sits downstream of UnifiedPVEngine.ingest_cycle(). Consumes one
CycleOutput per poll, extracts the signals needed by the classifier,
and returns a CycleEventOutput with all confirmed events for that cycle.

Usage
-----
    engine  = UnifiedPVEngine(registry)
    events  = EventAnalyticsModule(registry)

    while True:
        output       = engine.ingest_cycle(ts, readings, ...)
        cycle_events = events.ingest(output)

        for ev in cycle_events.new_events:
            print(f"NEW {ev.event_type.value}: {ev.affected_strings}")
        for ev in cycle_events.closed_events:
            print(f"CLOSED {ev.event_type.value} after {ev.duration_minutes:.0f} min")

    # Export full event log
    df = events.to_dataframe()
    df.to_csv("event_log.csv", index=False)
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional, Set

import pandas as pd

from .config import DEFAULT_EVENT_CONFIG, EventConfig
from .event_classifier import EventClassifier
from .event_schema import CycleEventOutput, EventRecord, EventType
from .event_tracker import EventTracker


class EventAnalyticsModule:
    def __init__(self, registry, config: EventConfig = DEFAULT_EVENT_CONFIG):
        self.registry = registry
        self.cfg      = config

        inverter_map: Dict[str, str] = {}
        for sid in registry.thea_ids():
            meta = registry.get(sid)
            if meta:
                inverter_map[sid] = meta.inverter_id

        self._classifier = EventClassifier(config, inverter_map)
        self._tracker    = EventTracker(config)
        self._n_delta    = len(registry.delta_ids())

        # Track previous cycle alarm state per string for recovery detection
        self._prev_fault: set = set()

    # ------------------------------------------------------------------
    # Main ingest method
    # ------------------------------------------------------------------

    def ingest(self, cycle_output) -> CycleEventOutput:
        """
        Consume one CycleOutput from UnifiedPVEngine and return the
        events detected this cycle.

        cycle_output : pv_unified_engine.output_schema.CycleOutput
        """
        ts = cycle_output.summary.timestamp

        # ── Extract signals from CycleOutput ─────────────────────────
        flagged:    Set[str] = set()
        recovering: Set[str] = set()
        delta_p_map: Dict[str, float] = {}
        fleet_p_ref: Optional[float] = cycle_output.summary.fleet_p_norm_median

        delta_offline_count = 0

        from pv_unified_engine.output_schema import AlarmLevel

        for sid, dec in cycle_output.decisions.items():
            if dec.inverter_type == "Status":
                # Status offline corroborates grid failure.
                # A Status string is "off" when it has a FAST_FAULT alarm
                # (alarm_aggregator sets FAST_FAULT when status_on=False in daylight)
                if dec.alarm_level.value == "FAST_FAULT":
                    delta_offline_count += 1
                continue

            # Flagged: confirmed fault OR fast fault this cycle
            if dec.alarm_level in (AlarmLevel.CONFIRMED_FAULT,
                                   AlarmLevel.FAST_FAULT):
                flagged.add(sid)
                # For strings with no delta_P (e.g. current=0 threshold breach)
                # use a high synthetic delta_P so the classifier sees them
                if sid not in delta_p_map:
                    delta_p_map[sid] = dec.delta_P if dec.delta_P is not None else 0.9

            # Also flag strings with significant delta_P even if not
            # yet past the persistence gate (feeds the classifier's
            # raw candidate logic before NPDFD confirms)
            if (dec.delta_P is not None
                    and dec.delta_P > self.cfg.delta_p_threshold):
                flagged.add(sid)
                delta_p_map[sid] = dec.delta_P

        # Recovering: string was in fault state LAST cycle, now NORMAL.
        # Build this AFTER the flagged loop so prev_fault is from previous cycle.
        current_fault: Set[str] = set()
        for sid, dec in cycle_output.decisions.items():
            if dec.inverter_type == "Status":
                continue
            if dec.alarm_level.value in ("CONFIRMED_FAULT", "FAST_FAULT"):
                current_fault.add(sid)
            # Transition: was faulted last cycle, now normal → recovering
            if (sid in self._prev_fault
                    and dec.alarm_level.value == "NORMAL"
                    and dec.P_norm is not None
                    and dec.P_norm > self.cfg.daylight_p_norm_floor):
                recovering.add(sid)
        self._prev_fault = current_fault

        delta_offline_frac = (
            delta_offline_count / self._n_delta
            if self._n_delta > 0 else 0.0
        )
        cloud_suppressed   = cycle_output.summary.cloud_event is not None
        n_active_thea      = cycle_output.summary.n_active_strings
        fleet_fraction     = (len(flagged) / n_active_thea
                              if n_active_thea > 0 else 0.0)

        # ── Classify ──────────────────────────────────────────────────
        candidates = self._classifier.classify(
            timestamp=ts,
            flagged_strings=flagged,
            recovering_strings=recovering,
            delta_p_map=delta_p_map,
            n_active_thea=n_active_thea,
            delta_offline_frac=delta_offline_frac,
            cloud_suppressed=cloud_suppressed,
            fleet_p_ref=fleet_p_ref,
        )

        # ── Track lifecycle ───────────────────────────────────────────
        cycle_ev = self._tracker.update(
            timestamp=ts,
            candidates=candidates,
            n_active_thea=n_active_thea,
            fleet_fraction=fleet_fraction,
            cloud_suppressed=cloud_suppressed,
        )

        # Fill in the fleet-level context the tracker doesn't have
        cycle_ev.n_flagged_strings = len(flagged)
        cycle_ev.fleet_fraction    = fleet_fraction

        return cycle_ev

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------

    def event_log(self) -> List[EventRecord]:
        """All events (open + closed) in chronological order."""
        return self._tracker.event_log()

    def open_events(self) -> List[EventRecord]:
        return self._tracker.open_events()

    def to_dataframe(self) -> pd.DataFrame:
        rows = [e.to_dict() for e in self.event_log()]
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)

    def print_summary(self) -> None:
        log = self.event_log()
        confirmed = [e for e in log if e.confirmed]
        if not confirmed:
            print("No confirmed events detected.")
            return

        print("\n" + "═" * 70)
        print("  PHASE 7 — EVENT ANALYTICS SUMMARY")
        print("═" * 70)
        print(f"  {'Event ID':<40} {'Type':<18} {'Opened':>6}  "
              f"{'Dur(min)':>8}  {'Strings'}")
        print(f"  {'-'*39} {'-'*17} {'-'*6}  {'-'*8}  {'-'*20}")
        for ev in sorted(confirmed, key=lambda e: e.opened_at):
            dur  = f"{ev.duration_minutes:.0f}" if ev.closed_at else "OPEN"
            strs = ", ".join(ev.affected_strings[:4])
            if len(ev.affected_strings) > 4:
                strs += f" +{len(ev.affected_strings)-4}"
            print(f"  {ev.event_id:<40} {ev.event_type.value:<18} "
                  f"{ev.opened_at.strftime('%H:%M'):>6}  {dur:>8}  {strs}")
        print("═" * 70)

        # Type breakdown
        from collections import Counter
        counts = Counter(e.event_type.value for e in confirmed)
        print("\n  Event type breakdown:")
        for etype, n in sorted(counts.items()):
            print(f"    {etype:<20}: {n}")
        print()
