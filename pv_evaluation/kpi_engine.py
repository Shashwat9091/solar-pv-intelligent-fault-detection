"""
KPI Engine — computes all six performance metrics.

Metric definitions and formulas
--------------------------------

1. SPECIFIC YIELD (kWh/kWp)
   The standard IEC 61724 string-level yield metric. Normalises
   energy output by installed capacity so strings of different
   ratings can be compared directly.

       SY_i = E_i (kWh) / P_rated_i (kWp)

   Fleet SY = total_energy_kwh / total_installed_kwp

   A healthy c-Si string in Chennai should produce ~4.5–5.5 kWh/kWp
   on a clear day. Sustained SY below this range (after weather
   normalisation) is the long-run indicator of system degradation.

2. AVAILABILITY (%)
   Fraction of scheduled operating time the string was NOT in a
   confirmed fault state.

       A_i = (operating_cycles - fault_cycles) / operating_cycles × 100

   Fleet availability = mean(A_i) across all Analog strings.
   Target: ≥ 98% for a well-maintained plant.

3. ENERGY LOSS (Wh per string, per day)
   Fault-induced production loss — the gap between what the string
   should have produced (fleet median baseline) and what it actually
   produced during confirmed fault windows.

       L_i = Σ max(0, (P_ref(t) − P_norm_i(t)) × P_rated_i × Δt_h)
             for all t where string i is in a fault state

   This is accumulated cycle-by-cycle inside FaultTracker.

4. FAULT DURATION (minutes, per event and total)
   Total time each string spent in a fault state across all discrete
   fault events. Computed from FaultEvent.duration_min.

       FD_i = Σ event.duration_min  for all closed events on string i

   Open (unresolved) events contribute their elapsed time so far.

5. MTBF — Mean Time Between Failures (hours)
   Average operating time between successive fault events.

       MTBF_i = operating_time_h / max(1, n_fault_events_i)

   Fleet MTBF = mean(MTBF_i) across strings with ≥ 1 fault event.
   Higher is better. A single-string MTBF below the fleet mean
   indicates a chronically problematic string.

6. MTTR — Mean Time To Repair (minutes)
   Average duration of a closed fault event. In this prototype,
   "repair" = the string returning to NORMAL for at least
   min_recovery_gap_cycles consecutive cycles. In a real deployment
   with a CMMS integration, this would be the maintenance ticket
   close time.

       MTTR_i = Σ event.duration_min / n_closed_events_i

   Fleet MTTR = mean(MTTR_i) across strings with ≥ 1 closed event.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional

from .config import EvaluationConfig
from .fault_tracker import FaultEvent, FaultTracker


class KPIResult:
    """Container for all six KPIs for one string or the fleet."""

    __slots__ = (
        "string_id",
        "specific_yield_kwh_kwp",
        "availability_pct",
        "energy_loss_wh",
        "fault_duration_min",
        "mtbf_hours",
        "mttr_min",
        "n_fault_events",
        "n_open_faults",
        "energy_generated_wh",
        "p_rated_w",
        "as_of",
    )

    def __init__(
        self,
        string_id:             str,
        specific_yield_kwh_kwp: Optional[float],
        availability_pct:      float,
        energy_loss_wh:        float,
        fault_duration_min:    float,
        mtbf_hours:            Optional[float],
        mttr_min:              Optional[float],
        n_fault_events:        int,
        n_open_faults:         int,
        energy_generated_wh:   float,
        p_rated_w:             Optional[float],
        as_of:                 dt.datetime,
    ):
        self.string_id              = string_id
        self.specific_yield_kwh_kwp = specific_yield_kwh_kwp
        self.availability_pct       = availability_pct
        self.energy_loss_wh         = energy_loss_wh
        self.fault_duration_min     = fault_duration_min
        self.mtbf_hours             = mtbf_hours
        self.mttr_min               = mttr_min
        self.n_fault_events         = n_fault_events
        self.n_open_faults          = n_open_faults
        self.energy_generated_wh    = energy_generated_wh
        self.p_rated_w              = p_rated_w
        self.as_of                  = as_of

    def to_dict(self) -> dict:
        return {
            "string_id":               self.string_id,
            "as_of":                   self.as_of.isoformat(),
            "p_rated_w":               self.p_rated_w,
            "energy_generated_wh":     round(self.energy_generated_wh, 2),
            "specific_yield_kwh_kwp":  round(self.specific_yield_kwh_kwp, 4)
                                       if self.specific_yield_kwh_kwp is not None else None,
            "availability_pct":        round(self.availability_pct, 2),
            "energy_loss_wh":          round(self.energy_loss_wh, 2),
            "fault_duration_min":      round(self.fault_duration_min, 1),
            "mtbf_hours":              round(self.mtbf_hours, 2)
                                       if self.mtbf_hours is not None else None,
            "mttr_min":                round(self.mttr_min, 1)
                                       if self.mttr_min is not None else None,
            "n_fault_events":          self.n_fault_events,
            "n_open_faults":           self.n_open_faults,
        }


class FleetKPIResult:
    """Fleet-wide aggregated KPIs."""

    def __init__(
        self,
        as_of:                       dt.datetime,
        total_energy_kwh:            float,
        total_installed_kwp:         float,
        fleet_specific_yield:        float,
        fleet_availability_pct:      float,
        total_energy_loss_wh:        float,
        total_fault_duration_min:    float,
        fleet_mtbf_hours:            Optional[float],
        fleet_mttr_min:              Optional[float],
        n_strings_with_active_fault: int,
        n_strings_total:             int,
        string_results:              Dict[str, KPIResult],
    ):
        self.as_of                       = as_of
        self.total_energy_kwh            = total_energy_kwh
        self.total_installed_kwp         = total_installed_kwp
        self.fleet_specific_yield        = fleet_specific_yield
        self.fleet_availability_pct      = fleet_availability_pct
        self.total_energy_loss_wh        = total_energy_loss_wh
        self.total_fault_duration_min    = total_fault_duration_min
        self.fleet_mtbf_hours            = fleet_mtbf_hours
        self.fleet_mttr_min              = fleet_mttr_min
        self.n_strings_with_active_fault = n_strings_with_active_fault
        self.n_strings_total             = n_strings_total
        self.string_results              = string_results

    def to_dict(self) -> dict:
        return {
            "as_of":                       self.as_of.isoformat(),
            "total_energy_kwh":            round(self.total_energy_kwh, 3),
            "total_installed_kwp":         round(self.total_installed_kwp, 2),
            "fleet_specific_yield_kwh_kwp": round(self.fleet_specific_yield, 4),
            "fleet_availability_pct":      round(self.fleet_availability_pct, 2),
            "total_energy_loss_wh":        round(self.total_energy_loss_wh, 2),
            "total_fault_duration_min":    round(self.total_fault_duration_min, 1),
            "fleet_mtbf_hours":            round(self.fleet_mtbf_hours, 2)
                                           if self.fleet_mtbf_hours else None,
            "fleet_mttr_min":              round(self.fleet_mttr_min, 1)
                                           if self.fleet_mttr_min else None,
            "n_strings_with_active_fault": self.n_strings_with_active_fault,
            "n_strings_total":             self.n_strings_total,
        }

    def print_summary(self) -> None:
        d = self.to_dict()
        print("\n" + "═" * 58)
        print(f"  PERFORMANCE EVALUATION REPORT  —  {self.as_of.strftime('%Y-%m-%d %H:%M UTC')}")
        print("═" * 58)
        print(f"  Fleet size              : {d['n_strings_total']} Analog strings")
        print(f"  Installed capacity      : {d['total_installed_kwp']} kWp")
        print(f"  Total energy generated  : {d['total_energy_kwh']} kWh")
        print(f"  Specific Yield          : {d['fleet_specific_yield_kwh_kwp']} kWh/kWp")
        print(f"  Fleet Availability      : {d['fleet_availability_pct']}%")
        print(f"  Total Energy Loss       : {d['total_energy_loss_wh']} Wh")
        print(f"  Total Fault Duration    : {d['total_fault_duration_min']} min")
        print(f"  Fleet MTBF              : {d['fleet_mtbf_hours']} h")
        print(f"  Fleet MTTR              : {d['fleet_mttr_min']} min")
        print(f"  Strings with open fault : {d['n_strings_with_active_fault']}")
        print("═" * 58)
        print(f"\n  {'String':<10} {'SY (kWh/kWp)':>13} {'Avail%':>8} "
              f"{'Loss (Wh)':>10} {'FD (min)':>9} {'MTBF (h)':>9} {'MTTR (min)':>10}")
        print(f"  {'-'*9} {'-'*13} {'-'*8} {'-'*10} {'-'*9} {'-'*9} {'-'*10}")
        for sid, r in sorted(self.string_results.items()):
            sy   = f"{r.specific_yield_kwh_kwp:.3f}" if r.specific_yield_kwh_kwp else "N/A"
            mtbf = f"{r.mtbf_hours:.1f}" if r.mtbf_hours else "—"
            mttr = f"{r.mttr_min:.1f}"   if r.mttr_min  else "—"
            flag = " ◄ FAULT" if r.n_open_faults > 0 else ""
            print(f"  {sid:<10} {sy:>13} {r.availability_pct:>7.1f}% "
                  f"{r.energy_loss_wh:>10.1f} {r.fault_duration_min:>9.1f} "
                  f"{mtbf:>9} {mttr:>10}{flag}")
        print()


class KPIEngine:
    def __init__(
        self,
        tracker:      FaultTracker,
        config:       EvaluationConfig,
        p_rated_map:  Dict[str, float],   # {string_id: p_rated_w}
    ):
        self.tracker     = tracker
        self.cfg         = config
        self.p_rated_map = p_rated_map

        # Running energy accumulators (Wh), updated externally each cycle.
        # Keyed by string_id. Updated via update_energy().
        self._energy_wh: Dict[str, float] = {}

    def update_energy(self, string_id: str, energy_today_wh: float) -> None:
        """
        Called each cycle with the running daily energy from Module 2.
        Overwrites rather than accumulates — Module 2 already integrates
        the trapezoid, so we just take the latest value.
        """
        self._energy_wh[string_id] = energy_today_wh

    def compute(self, as_of: dt.datetime) -> FleetKPIResult:
        """
        Compute all six KPIs for every string and the fleet as a whole.
        Safe to call at any point during the day — open fault events
        contribute their elapsed time so far.
        """
        string_results: Dict[str, KPIResult] = {}

        for sid in self.tracker.all_string_ids():
            p_rated_w = self.p_rated_map.get(sid)
            summary   = self.tracker.summary(sid)
            events    = self.tracker.get_events(sid)
            open_ev   = self.tracker.get_open_event(sid)

            # Operating time in hours
            op_h = (summary["total_operating_cycles"]
                    * self.cfg.cycle_seconds / 3600.0)

            # ── 1. Specific Yield ─────────────────────────────────────
            energy_wh = self._energy_wh.get(sid, 0.0)
            sy = (energy_wh / 1000.0) / (p_rated_w / 1000.0) if p_rated_w else None

            # ── 2. Availability ───────────────────────────────────────
            op_cyc    = summary["total_operating_cycles"]
            fault_cyc = summary["total_fault_cycles"]
            avail_pct = (
                max(0.0, (op_cyc - fault_cyc) / op_cyc * 100.0)
                if op_cyc > 0 else 100.0
            )

            # ── 3. Energy Loss ────────────────────────────────────────
            energy_loss_wh = summary["total_energy_loss_wh"]

            # ── 4. Fault Duration ─────────────────────────────────────
            closed_events = [e for e in events if not e.is_open]
            fault_dur_min = sum(e.duration_min for e in closed_events)
            # Add elapsed time of any currently open event
            if open_ev is not None:
                elapsed = (as_of - open_ev.opened_at).total_seconds() / 60.0
                fault_dur_min += elapsed

            # ── 5. MTBF ──────────────────────────────────────────────
            n_events = len(events)
            mtbf_h   = op_h / n_events if n_events > 0 and op_h > 0 else None

            # ── 6. MTTR ──────────────────────────────────────────────
            mttr_min = (
                sum(e.duration_min for e in closed_events) / len(closed_events)
                if closed_events else None
            )

            string_results[sid] = KPIResult(
                string_id=sid,
                specific_yield_kwh_kwp=sy,
                availability_pct=avail_pct,
                energy_loss_wh=energy_loss_wh,
                fault_duration_min=fault_dur_min,
                mtbf_hours=mtbf_h,
                mttr_min=mttr_min,
                n_fault_events=n_events,
                n_open_faults=1 if open_ev else 0,
                energy_generated_wh=energy_wh,
                p_rated_w=p_rated_w,
                as_of=as_of,
            )

        # ── Fleet aggregation ─────────────────────────────────────────
        results = list(string_results.values())

        total_energy_kwh    = sum(r.energy_generated_wh for r in results) / 1000.0
        total_installed_kwp = sum(
            r.p_rated_w for r in results if r.p_rated_w
        ) / 1000.0

        fleet_sy = (
            total_energy_kwh / total_installed_kwp
            if total_installed_kwp > 0 else 0.0
        )
        fleet_avail = (
            sum(r.availability_pct for r in results) / len(results)
            if results else 100.0
        )
        total_loss     = sum(r.energy_loss_wh    for r in results)
        total_fault_d  = sum(r.fault_duration_min for r in results)

        mtbf_vals = [r.mtbf_hours for r in results if r.mtbf_hours is not None]
        mttr_vals = [r.mttr_min   for r in results if r.mttr_min   is not None]

        fleet_mtbf = sum(mtbf_vals) / len(mtbf_vals) if mtbf_vals else None
        fleet_mttr = sum(mttr_vals) / len(mttr_vals) if mttr_vals else None

        n_open = sum(r.n_open_faults for r in results)

        return FleetKPIResult(
            as_of=as_of,
            total_energy_kwh=total_energy_kwh,
            total_installed_kwp=total_installed_kwp,
            fleet_specific_yield=fleet_sy,
            fleet_availability_pct=fleet_avail,
            total_energy_loss_wh=total_loss,
            total_fault_duration_min=total_fault_d,
            fleet_mtbf_hours=fleet_mtbf,
            fleet_mttr_min=fleet_mttr,
            n_strings_with_active_fault=n_open,
            n_strings_total=len(results),
            string_results=string_results,
        )
