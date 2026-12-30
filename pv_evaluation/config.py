"""
Configuration for the Performance Evaluation Module (Phase 7).

All thresholds and parameters in one place.
"""

from dataclasses import dataclass, field
from typing import Set


@dataclass(frozen=True)
class EvaluationConfig:

    # --- Cycle ---
    # Nominal polling cycle in seconds (must match engine config).
    cycle_seconds: float = 60.0

    # --- Alarm levels that constitute a fault (downtime) ---
    # CONFIRMED_FAULT and FAST_FAULT both count as downtime.
    # RISK_FLAG and CLOUD_EVENT do not.
    fault_alarm_levels: Set[str] = field(
        default_factory=lambda: {"CONFIRMED_FAULT", "FAST_FAULT"}
    )

    # --- Specific Yield ---
    # Reporting window for yield aggregation: "daily" | "lifetime"
    yield_window: str = "daily"

    # --- Energy Loss ---
    # Baseline for expected energy during a fault window.
    # "fleet_median" = use the fleet median P_norm × P_rated as the
    # counterfactual (what the string *should* have produced).
    energy_loss_baseline: str = "fleet_median"

    # --- Availability ---
    # Operating hours per day (dawn to dusk gate). Used as the
    # denominator for daily availability. At 1-min cadence,
    # 720 cycles = 12 operating hours.
    operating_cycles_per_day: int = 720

    # --- MTBF / MTTR ---
    # Minimum gap between two fault events (in cycles) to consider
    # them separate faults rather than one continuous event with a
    # brief recovery. E.g. 3 cycles = 3 minutes.
    min_recovery_gap_cycles: int = 3


DEFAULT_CONFIG = EvaluationConfig()
