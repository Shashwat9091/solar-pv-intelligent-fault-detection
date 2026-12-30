"""
EvaluationModule — Phase 7 plug-in for the unified engine pipeline.

Sits downstream of UnifiedPVEngine.ingest_cycle() and consumes
CycleOutput objects one at a time, maintaining running KPI state
across the entire operating day.

Usage
-----
    from pv_evaluation import EvaluationModule
    from pv_unified_engine import UnifiedPVEngine
    from pv_unified_engine.string_registry import StringRegistry

    registry = StringRegistry.from_csv("string_schedule.csv")
    engine   = UnifiedPVEngine(registry)
    evaluator = EvaluationModule(registry)

    for each polling cycle:
        output    = engine.ingest_cycle(timestamp, raw_readings, ...)
        evaluator.ingest(output)

    # At any point (e.g. end of day, every 15 minutes):
    report = evaluator.compute_kpis()
    report.print_summary()
    df     = evaluator.to_dataframe()
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional

from .config import DEFAULT_CONFIG, EvaluationConfig
from .fault_tracker import FaultTracker
from .kpi_engine import FleetKPIResult, KPIEngine


class EvaluationModule:
    def __init__(
        self,
        registry,                              # StringRegistry
        config: EvaluationConfig = DEFAULT_CONFIG,
    ):
        self.registry = registry
        self.cfg      = config

        # Build static p_rated map for KPI engine
        self._p_rated: Dict[str, float] = {
            sid: registry.get(sid).p_rated_w
            for sid in registry.thea_ids()
            if registry.get(sid).p_rated_w
        }

        self._tracker = FaultTracker(config)
        self._kpi     = KPIEngine(self._tracker, config, self._p_rated)

        # History of fleet KPI snapshots (optional periodic capture)
        self._history: List[FleetKPIResult] = []

        self._last_ts: Optional[dt.datetime] = None

    # ------------------------------------------------------------------
    # Main ingestion method
    # ------------------------------------------------------------------

    def ingest(self, cycle_output) -> None:
        """
        Consume one CycleOutput from UnifiedPVEngine and update all
        KPI state. Call this immediately after every ingest_cycle().

        cycle_output : pv_unified_engine.output_schema.CycleOutput
        """
        ts = cycle_output.summary.timestamp
        self._last_ts = ts

        for sid, decision in cycle_output.decisions.items():
            # Skip Status strings — no power telemetry to evaluate
            if decision.inverter_type == "Status":
                continue

            meta = self.registry.get(sid)
            if meta is None:
                continue

            # Pull fleet reference from any decision that has it
            # (all Analog decisions share the same fleet_p_ref this cycle)
            fleet_p_ref = None
            for d in cycle_output.decisions.values():
                if hasattr(d, "P_norm") and d.P_norm is not None:
                    # We stored fleet_p_ref in the feature dict during analytics;
                    # the closest proxy available on StringDecision is:
                    # fleet_p_norm_median from the summary.
                    fleet_p_ref = cycle_output.summary.fleet_p_norm_median
                    break

            # Update fault tracker
            self._tracker.update(
                timestamp=ts,
                string_id=sid,
                alarm_level=decision.alarm_level.value,
                P_norm=decision.P_norm,
                P_rated_w=meta.p_rated_w,
                fleet_p_ref=fleet_p_ref,
                data_quality=decision.data_quality,
            )

            # Update energy accumulator from decision's delta_P context.
            # The analytics module stores running energy in the feature
            # vector; we surface it via a side-channel attribute added
            # to StringDecision if available, otherwise skip.
            energy_wh = getattr(decision, "energy_today_wh", None)
            if energy_wh is not None:
                self._kpi.update_energy(sid, energy_wh)

    def ingest_energy(self, string_id: str, energy_today_wh: float) -> None:
        """
        Alternative energy update when energy_today_wh is passed
        separately (e.g. directly from Module 2 feature dicts).
        Use this if StringDecision does not carry energy_today_wh.
        """
        self._kpi.update_energy(string_id, energy_today_wh)

    # ------------------------------------------------------------------
    # KPI computation and reporting
    # ------------------------------------------------------------------

    def compute_kpis(
        self, as_of: Optional[dt.datetime] = None
    ) -> FleetKPIResult:
        """
        Compute all six KPIs for every string and the fleet.
        Safe to call at any point during the day.
        """
        ts = as_of or self._last_ts or dt.datetime.now(dt.timezone.utc)
        return self._kpi.compute(ts)

    def snapshot(self) -> Optional[FleetKPIResult]:
        """
        Compute KPIs and store the result in the internal history log.
        Call this periodically (e.g. every 15 minutes) to build a
        time-series of KPI evolution across the day.
        """
        result = self.compute_kpis()
        self._history.append(result)
        return result

    def history(self) -> List[FleetKPIResult]:
        return list(self._history)

    def to_dataframe(self):
        """
        Export the latest KPI results as a pandas DataFrame.
        One row per string.
        """
        import pandas as pd
        result = self.compute_kpis()
        return pd.DataFrame([r.to_dict() for r in result.string_results.values()])

    def fault_log(self):
        """
        Export a flat DataFrame of every discrete fault event
        recorded across all strings.
        """
        import pandas as pd
        rows = []
        for sid in self._tracker.all_string_ids():
            for ev in self._tracker.get_events(sid):
                rows.append({
                    "string_id":       ev.string_id,
                    "fault_type":      ev.fault_type,
                    "opened_at":       ev.opened_at.isoformat(),
                    "closed_at":       ev.closed_at.isoformat() if ev.closed_at else None,
                    "duration_min":    round(ev.duration_min, 1),
                    "energy_loss_wh":  round(ev.energy_loss_wh, 2),
                    "n_fault_cycles":  ev.n_fault_cycles,
                    "is_open":         ev.is_open,
                })
        return pd.DataFrame(rows)

    def reset_day(self) -> None:
        """
        Reset energy accumulators at midnight for a new operating day.
        Fault tracker state is NOT reset — multi-day faults persist.
        """
        self._kpi._energy_wh.clear()
