"""
Phase 10 pipeline runner.

Drives the REAL Phase 6/7/8/9 modules (pv_unified_engine, pv_events,
pv_evaluation, pv_ml) over one synthetic operating day and writes
consolidated output files that the Streamlit dashboard reads.

No analytics logic lives here -- this file only wires together the
already-validated modules and persists their outputs, exactly the way
the live SCADA polling loop described in the project handoff would.

Run:
    python pipeline/run_pipeline.py
Outputs land in pipeline/output/.
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pv_unified_engine import UnifiedPVEngine
from pv_unified_engine.string_registry import StringRegistry
from pv_unified_engine.config import EngineConfig, Module3Config
from pv_events import EventAnalyticsModule
from pv_evaluation import EvaluationModule
from pv_ml import MLModule

from data_generator import generate_day, ANALOG_STRINGS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "output")


def run(date: dt.date | None = None, seed: int = 42) -> dict:
    date = date or dt.date(2026, 7, 4)
    os.makedirs(OUT_DIR, exist_ok=True)

    registry = StringRegistry.from_csv(os.path.join(ROOT, "string_schedule.csv"))
    engine = UnifiedPVEngine(
        registry,
        config=EngineConfig(module3=Module3Config(cusum_h=8.0, npdfd_theta=0.15)),
    )
    events = EventAnalyticsModule(registry)
    evaluator = EvaluationModule(registry)
    ml = MLModule(registry)

    # Track accumulated Wh energy per string using trapezoidal integration
    # of instantaneous power (P_norm * p_rated), then feed into the
    # evaluator's energy accumulator exactly as the live loop would.
    energy_wh = {sid: 0.0 for sid in ANALOG_STRINGS}
    last_ts: dt.datetime | None = None

    decision_rows: list[dict] = []
    summary_rows: list[dict] = []

    for ts, raw, status, irr, t_mod in generate_day(date, seed=seed):
        output = engine.ingest_cycle(
            timestamp=ts,
            raw_readings=raw,
            status_readings=status,
            irradiance_wm2=irr,
            t_module_c=t_mod,
        )

        dt_h = ((ts - last_ts).total_seconds() / 3600.0) if last_ts else (1.0 / 60.0)
        last_ts = ts
        for sid, dec in output.decisions.items():
            if dec.inverter_type == "Analog" and dec.P_norm is not None:
                p_rated = ANALOG_STRINGS[sid]
                energy_wh[sid] += dec.P_norm * p_rated * dt_h
                evaluator.ingest_energy(sid, energy_wh[sid])

        cycle_events = events.ingest(output)
        evaluator.ingest(output)
        ml.ingest_cycle(output)

        if len(summary_rows) % 15 == 0:
            evaluator.snapshot()

        decision_rows.extend(output.to_flat_records())
        s = output.summary
        summary_rows.append({
            "timestamp": s.timestamp.isoformat(),
            "n_active_strings": s.n_active_strings,
            "fleet_p_norm_median": s.fleet_p_norm_median,
            "fleet_p_norm_std": s.fleet_p_norm_std,
            "n_confirmed_faults": s.n_confirmed_faults,
            "n_fast_faults": s.n_fast_faults,
            "n_risk_flags": s.n_risk_flags,
            "n_data_gaps": s.n_data_gaps,
            "cloud_event": bool(s.cloud_event),
            "irradiance_wm2": irr,
            "t_module_c": t_mod,
        })

    decisions_df = pd.DataFrame(decision_rows)
    summary_df = pd.DataFrame(summary_rows)

    kpi_result = evaluator.compute_kpis()
    kpi_df = pd.DataFrame([r.to_dict() for r in kpi_result.string_results.values()])
    fleet_kpi = kpi_result.to_dict()

    history_rows = [h.to_dict() for h in evaluator.history()]
    pd.DataFrame(history_rows).to_csv(os.path.join(OUT_DIR, "fleet_kpi_history.csv"), index=False)

    event_log_df = events.to_dataframe()
    fault_log_df = evaluator.fault_log()

    ml_result = ml.run(kpi_result, engine)

    decisions_df.to_parquet(os.path.join(OUT_DIR, "decisions.parquet"), index=False)
    summary_df.to_parquet(os.path.join(OUT_DIR, "cycle_summary.parquet"), index=False)
    kpi_df.to_csv(os.path.join(OUT_DIR, "kpi_by_string.csv"), index=False)
    pd.Series(fleet_kpi).to_json(os.path.join(OUT_DIR, "fleet_kpi.json"))
    event_log_df.to_csv(os.path.join(OUT_DIR, "event_log.csv"), index=False)
    fault_log_df.to_csv(os.path.join(OUT_DIR, "fault_log.csv"), index=False)
    ml_result.combined_labels.to_csv(os.path.join(OUT_DIR, "ml_labels.csv"), index=False)
    ml_result.feature_matrix.to_csv(os.path.join(OUT_DIR, "ml_feature_matrix.csv"))
    ml_result.shap_to_csv(os.path.join(OUT_DIR, "shap_explanations.csv"))

    meta = {
        "date": date.isoformat(),
        "seed": seed,
        "n_cycles": len(summary_df),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    pd.Series(meta).to_json(os.path.join(OUT_DIR, "run_meta.json"))

    print(f"Pipeline run complete: {len(summary_df)} cycles, "
          f"{len(event_log_df)} events, {len(decisions_df)} decision rows.")
    return meta


if __name__ == "__main__":
    _seed = int(os.environ.get("PIPELINE_SEED", "42"))
    run(seed=_seed)
