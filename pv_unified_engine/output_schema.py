"""
Output schema for the Unified PV Engine.

Every call to engine.ingest_cycle() returns a CycleOutput containing:
  - one StringDecision per active string
  - a CycleSummary with fleet-wide context
  - a list of CloudEvent records if a transient was detected this cycle

These are explicit dataclasses, not dicts, so schema changes are
visible as code diffs rather than silent KeyErrors downstream.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class AlarmLevel(str, Enum):
    """
    Tiered alarm hierarchy, ordered by severity.

    CONFIRMED_FAULT  — NPDFD persistence gate fired: deviation has been
                       sustained for ≥W consecutive non-cloud cycles.
                       Requires operator action.

    FAST_FAULT       — Threshold breach (string below floor current) or
                       CUSUM threshold crossed. Sharp onset detected.
                       Requires prompt operator attention.

    RISK_FLAG        — Isolation Forest anomaly score elevated but no
                       hard rule fired. Flag for human review; may be a
                       novel fault mode. No immediate action required.

    CLOUD_EVENT      — Transient filter suppressed a fleet-wide dip.
                       Informational only.

    NORMAL           — No signals active.

    DATA_GAP         — Gap in this string's data exceeded the max gap
                       threshold; features unreliable this cycle.
    """
    CONFIRMED_FAULT = "CONFIRMED_FAULT"
    FAST_FAULT      = "FAST_FAULT"
    RISK_FLAG       = "RISK_FLAG"
    CLOUD_EVENT     = "CLOUD_EVENT"
    NORMAL          = "NORMAL"
    DATA_GAP        = "DATA_GAP"


@dataclass
class StringDecision:
    """Per-string decision output for one polling cycle."""
    timestamp:            dt.datetime
    string_id:            str
    inverter_type:        str          # "Analog" | "Status"
    alarm_level:          AlarmLevel

    # --- Signals active this cycle ---
    # Each True entry is an active signal contributing to the alarm level.
    signal_threshold:     bool = False  # current below floor
    signal_hampel_spike:  bool = False  # Hampel flagged this cycle
    signal_npdfd:         bool = False  # NPDFD persistence gate fired
    signal_cusum:         bool = False  # CUSUM threshold crossed
    signal_if_risk:       bool = False  # IF score elevated
    cloud_suppressed:     bool = False  # transient filter suppressed this cycle

    # --- Key metrics this cycle (None if unavailable) ---
    P_norm:               Optional[float] = None
    delta_P:              Optional[float] = None
    cusum_score:          Optional[float] = None
    if_score:             Optional[float] = None
    npdfd_counter:        int = 0        # consecutive fault-candidate cycles so far

    # --- Human-readable explanation ---
    explanation:          str = ""
    data_quality:         str = "ok"     # "ok" | "gap" | "imputed" | "binary_only"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"]   = self.timestamp.isoformat()
        d["alarm_level"] = self.alarm_level.value
        return d


@dataclass
class CloudEvent:
    """Emitted when the NPDFD transient filter suppresses a fleet-wide dip."""
    timestamp:       dt.datetime
    fraction_flagged: float    # fraction of active strings that were fault-candidates
    n_strings:       int       # number of strings in fleet this cycle
    explanation:     str = "Fleet-wide simultaneous dip suppressed — weather transient"


@dataclass
class CycleSummary:
    """Fleet-wide context for one polling cycle."""
    timestamp:              dt.datetime
    n_active_strings:       int
    fleet_p_norm_median:    Optional[float]
    fleet_p_norm_std:       Optional[float]
    n_confirmed_faults:     int
    n_fast_faults:          int
    n_risk_flags:           int
    n_data_gaps:            int
    cloud_event:            Optional[CloudEvent]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


@dataclass
class CycleOutput:
    """The complete output of one engine.ingest_cycle() call."""
    summary:   CycleSummary
    decisions: Dict[str, StringDecision]  # keyed by string_id

    # Convenience accessors
    def faults(self) -> List[StringDecision]:
        return [d for d in self.decisions.values()
                if d.alarm_level in (AlarmLevel.CONFIRMED_FAULT, AlarmLevel.FAST_FAULT)]

    def risk_flags(self) -> List[StringDecision]:
        return [d for d in self.decisions.values()
                if d.alarm_level == AlarmLevel.RISK_FLAG]

    def to_flat_records(self) -> List[dict]:
        """Flatten to a list of dicts suitable for CSV/DataFrame export."""
        return [d.to_dict() for d in self.decisions.values()]
