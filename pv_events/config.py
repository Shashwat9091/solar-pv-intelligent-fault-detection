"""
Configuration for Phase 7 — Event Analytics Engine.

Every threshold for every event type lives here.
Physical reasoning is documented alongside each parameter.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class EventConfig:

    # ── Shared ────────────────────────────────────────────────────────
    # Nominal cycle duration in seconds.
    cycle_seconds: float = 60.0

    # delta_P threshold: string is a candidate if it deviates this much
    # below the fleet median. Mirrors NPDFD's theta.
    delta_p_threshold: float = 0.15

    # P_norm floor: below this the plant is not in daylight — suppress
    # all event detection to avoid dawn/dusk noise.
    daylight_p_norm_floor: float = 0.05

    # Minimum active Analog strings for cross-sectional logic to be valid.
    min_active_strings: int = 4

    # ── Event 1: String Fault ─────────────────────────────────────────
    # Maximum number of flagged strings to still call it a single-string
    # event (vs. upgrading to EVENT 2).
    string_fault_max_strings: int = 1

    # Persistence cycles before a string fault is CONFIRMED.
    # Matches NPDFD's W gate.
    string_fault_persistence: int = 5

    # ── Event 2: Multiple String Drop ────────────────────────────────
    # Flagged count must be in (string_fault_max_strings, multi_max].
    multi_string_max: int = 5

    # Fleet fraction ceiling: above this it's probably an inverter trip
    # or grid failure, not just a few random strings.
    multi_string_max_fraction: float = 0.30

    # Persistence before confirmed.
    multi_string_persistence: int = 3

    # ── Event 3: Inverter Trip ────────────────────────────────────────
    # Fraction of an inverter's strings that must be flagged to call it
    # a trip (1.0 = all strings on that inverter down).
    # 0.85 allows for one string on the inverter having a data gap.
    inverter_trip_fraction: float = 0.85

    # Maximum fleet fraction still consistent with an inverter trip
    # rather than a grid failure.
    inverter_trip_max_fleet_fraction: float = 0.55

    # Persistence cycles. Inverter trips are typically hard-edged
    # (not gradual) so a shorter persistence is appropriate.
    inverter_trip_persistence: int = 2

    # ── Event 4: Grid Failure ─────────────────────────────────────────
    # Fleet fraction above which we call it a grid failure.
    # 0.60 = more than 60% of the active fleet drops simultaneously.
    grid_failure_fleet_fraction: float = 0.60

    # If Status inverters are also offline this lowers the threshold
    # (strong corroborating evidence of upstream grid issue).
    grid_failure_delta_offline_fraction: float = 0.50  # fraction of Status strings offline

    # Persistence: grid failures are hard-edged; 1 cycle is sufficient
    # to trigger an alert, but 2 cycles avoids a single bad poll.
    grid_failure_persistence: int = 2

    # ── Event 5: Reconnection ─────────────────────────────────────────
    # Minimum number of strings that must simultaneously recover
    # (CUSUM upper alarm OR transition from fault → normal) for a
    # reconnection event to be declared rather than an individual
    # string self-clearing.
    reconnection_min_strings: int = 2

    # Persistence before confirmed. 1 = confirm on first cycle of
    # simultaneous recovery (appropriate since recovery is instantaneous).
    reconnection_persistence: int = 1

    # ── Recovery gap ──────────────────────────────────────────────────
    # Minimum consecutive clean cycles after an event before it is
    # considered resolved (same concept as NPDFD persistence gate,
    # applied in reverse for closure).
    recovery_gap_cycles: int = 3


DEFAULT_EVENT_CONFIG = EventConfig()
