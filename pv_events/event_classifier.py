"""
Event Classifier — stateless per-cycle classification logic.

Takes the pre-computed signals for one cycle and returns a list of
EventType candidates with their affected strings/inverters. No state
is kept here — persistence gating and lifecycle management are in
EventTracker. This separation means the classification rules can be
unit-tested in isolation without any stateful bookkeeping.

Detection logic summary
-----------------------

Inputs per cycle:
  flagged_strings  : set of string_ids whose delta_P > theta this cycle
  recovering_strings: set of string_ids with CUSUM upper alarm (recovery)
  fleet_fraction   : len(flagged) / n_active_thea
  delta_p_map      : {string_id: delta_P} for all active strings
  inverter_map     : {string_id: inverter_id} from StringRegistry
  delta_offline    : fraction of Status inverters reporting OFF
  cloud_suppressed : True if NPDFD transient filter fired this cycle

Priority cascade (checked top-to-bottom, first match wins per scope):

  1. RECONNECTION   — simultaneous recovery across ≥ N strings.
     Checked first because a reconnection can co-occur with the tail
     of a grid failure and we want to log both.

  2. GRID_FAILURE   — fleet_fraction ≥ grid_failure_fleet_fraction
     OR (fleet_fraction ≥ 0.5 AND delta_offline ≥ threshold).
     Cloud events are NOT grid failures even if fleet_fraction is high
     — the cloud_suppressed flag from NPDFD disambiguates.

  3. INVERTER_TRIP  — ≥ inverter_trip_fraction of one inverter's
     strings are flagged AND fleet_fraction < inverter_trip_max.
     Checked after grid failure so a full-fleet trip doesn't get
     misclassified as N simultaneous inverter trips.

  4. MULTIPLE_STRING — flagged count in (1, multi_string_max] AND
     flagged strings span more than one inverter (excludes the case
     where it is an inverter trip already caught above).

  5. STRING_FAULT   — exactly 1 string flagged (or flagged count ≤
     string_fault_max_strings from the same inverter after inverter
     trip check passes).
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional, Set, Tuple

from .config import EventConfig
from .event_schema import EventRecord, EventType, EVENT_DESCRIPTION


class _Candidate:
    """Internal: a candidate event before persistence confirmation."""
    __slots__ = ("event_type", "affected_strings", "affected_inverters",
                 "fleet_fraction", "mean_delta_p")

    def __init__(self, event_type, affected_strings, affected_inverters,
                 fleet_fraction, mean_delta_p):
        self.event_type         = event_type
        self.affected_strings   = affected_strings
        self.affected_inverters = affected_inverters
        self.fleet_fraction     = fleet_fraction
        self.mean_delta_p       = mean_delta_p


class EventClassifier:
    def __init__(self, config: EventConfig, inverter_map: Dict[str, str]):
        """
        config       : EventConfig
        inverter_map : {string_id: inverter_id} — from StringRegistry,
                       built once at startup and passed in.
        """
        self.cfg          = config
        self.inverter_map = inverter_map

        # Reverse map: {inverter_id: [string_ids]}
        self.inverter_strings: Dict[str, List[str]] = {}
        for sid, inv in inverter_map.items():
            self.inverter_strings.setdefault(inv, []).append(sid)

    def classify(
        self,
        timestamp:          dt.datetime,
        flagged_strings:    Set[str],
        recovering_strings: Set[str],
        delta_p_map:        Dict[str, float],
        n_active_thea:      int,
        delta_offline_frac: float = 0.0,
        cloud_suppressed:   bool  = False,
        fleet_p_ref:        Optional[float] = None,
    ) -> List[_Candidate]:
        """
        Classify one cycle. Returns a list of _Candidate objects
        (may be empty, or contain more than one if e.g. a
        reconnection coincides with the tail of a grid event).
        """
        candidates: List[_Candidate] = []

        # Guard: not enough active strings or below daylight floor
        if n_active_thea < self.cfg.min_active_strings:
            return candidates
        if fleet_p_ref is not None and fleet_p_ref < self.cfg.daylight_p_norm_floor:
            return candidates

        fleet_fraction = (len(flagged_strings) / n_active_thea
                          if n_active_thea > 0 else 0.0)

        # ── 1. RECONNECTION ──────────────────────────────────────────
        if len(recovering_strings) >= self.cfg.reconnection_min_strings:
            inv_set = list({self.inverter_map.get(s, "?")
                            for s in recovering_strings})
            candidates.append(_Candidate(
                event_type=EventType.RECONNECTION,
                affected_strings=sorted(recovering_strings),
                affected_inverters=inv_set,
                fleet_fraction=len(recovering_strings) / n_active_thea,
                mean_delta_p=None,
            ))

        # ── 2. GRID FAILURE ──────────────────────────────────────────
        # Cloud events are NOT grid failures — they are weather.
        # The NPDFD transient filter already raises cloud_suppressed
        # when the fleet drops together due to irradiance. A true grid
        # failure also drops the fleet but is distinguished by:
        #   (a) Status inverters going offline simultaneously
        #   (b) The drop being a hard step (not a gradual irradiance ramp)
        # We rely on cloud_suppressed to block the cloud case; Status
        # offline status provides positive evidence of grid origin.
        grid_by_fraction = fleet_fraction >= self.cfg.grid_failure_fleet_fraction
        grid_by_delta    = (fleet_fraction >= 0.5 and
                            delta_offline_frac >= self.cfg.grid_failure_delta_offline_fraction)

        if (grid_by_fraction or grid_by_delta) and not cloud_suppressed:
            affected_invs = sorted({self.inverter_map.get(s, "?")
                                    for s in flagged_strings})
            mean_dp = (sum(delta_p_map.get(s, 0.0) for s in flagged_strings)
                       / max(len(flagged_strings), 1))
            candidates.append(_Candidate(
                event_type=EventType.GRID_FAILURE,
                affected_strings=sorted(flagged_strings),
                affected_inverters=affected_invs,
                fleet_fraction=fleet_fraction,
                mean_delta_p=mean_dp,
            ))
            # Grid failure subsumes everything else this cycle
            return candidates

        # ── 3. INVERTER TRIP ─────────────────────────────────────────
        # Check each inverter: if ≥ trip_fraction of its strings are
        # flagged AND the fleet fraction is below the grid threshold,
        # it's an inverter-scope event, not fleet-wide.
        if fleet_fraction < self.cfg.inverter_trip_max_fleet_fraction:
            if fleet_p_ref is not None and fleet_p_ref > 0.08:
                for inv_id, inv_strings in self.inverter_strings.items():
                    # All Analog strings on this inverter (denominator for trip fraction)
                    # Use the full inv_strings list, not just flagged ones.
                    all_thea_on_inv = [s for s in inv_strings
                                       if self.inverter_map.get(s) == inv_id]
                    if not all_thea_on_inv:
                        all_thea_on_inv = inv_strings   # fallback
                    flagged_on_inv = [s for s in all_thea_on_inv if s in flagged_strings]
                    trip_frac = len(flagged_on_inv) / max(len(all_thea_on_inv), 1)
                    # Require either: all strings flagged (any inverter size),
                    # OR ≥ trip_fraction AND at least 2 strings flagged.
                    # This prevents a single-string drop on a multi-string
                    # inverter from being misclassified as an inverter trip.
                    # Hard-drop detection: a string at near-zero output
                    # (delta_P > 0.7) is almost certainly a trip even if
                    # its peer on the same inverter hasn't been flagged yet
                    # due to polling lag or noise threshold differences.
                    hard_dropped = [s for s in all_thea_on_inv
                                    if delta_p_map.get(s, 0.0) > 0.7]
                    if hard_dropped and len(hard_dropped) >= 1:
                        # Treat all strings on this inverter as affected
                        flagged_on_inv = sorted(set(flagged_on_inv) | set(hard_dropped))
                        trip_frac      = len(flagged_on_inv) / max(len(all_thea_on_inv), 1)

                    is_trip = (
                        (len(flagged_on_inv) >= 2 and trip_frac >= self.cfg.inverter_trip_fraction)
                        or (len(all_thea_on_inv) == 1 and trip_frac == 1.0)
                        or (len(hard_dropped) >= 1 and trip_frac >= 0.5)
                    )
                    if is_trip:
                        mean_dp = (sum(delta_p_map.get(s, 0.0) for s in flagged_on_inv)
                                   / max(len(flagged_on_inv), 1))
                        candidates.append(_Candidate(
                            event_type=EventType.INVERTER_TRIP,
                            affected_strings=sorted(flagged_on_inv),
                            affected_inverters=[inv_id],
                            fleet_fraction=trip_frac,
                            mean_delta_p=mean_dp,
                        ))

        # Collect string_ids already covered by an inverter trip
        trip_covered: Set[str] = set()
        for c in candidates:
            if c.event_type == EventType.INVERTER_TRIP:
                trip_covered.update(c.affected_strings)

        # Remaining flagged strings not covered by any inverter trip
        remaining = flagged_strings - trip_covered

        # ── 4. MULTIPLE STRING DROP ──────────────────────────────────
        if (self.cfg.string_fault_max_strings
                < len(remaining)
                <= self.cfg.multi_string_max
                and fleet_fraction <= self.cfg.multi_string_max_fraction):
            invs = sorted({self.inverter_map.get(s, "?") for s in remaining})
            mean_dp = (sum(delta_p_map.get(s, 0.0) for s in remaining)
                       / max(len(remaining), 1))
            candidates.append(_Candidate(
                event_type=EventType.MULTIPLE_STRING,
                affected_strings=sorted(remaining),
                affected_inverters=invs,
                fleet_fraction=len(remaining) / n_active_thea,
                mean_delta_p=mean_dp,
            ))

        # ── 5. STRING FAULT ──────────────────────────────────────────
        elif 0 < len(remaining) <= self.cfg.string_fault_max_strings:
            for sid in sorted(remaining):
                inv_id = self.inverter_map.get(sid, "?")
                candidates.append(_Candidate(
                    event_type=EventType.STRING_FAULT,
                    affected_strings=[sid],
                    affected_inverters=[inv_id],
                    fleet_fraction=1.0 / n_active_thea,
                    mean_delta_p=delta_p_map.get(sid),
                ))

        return candidates
