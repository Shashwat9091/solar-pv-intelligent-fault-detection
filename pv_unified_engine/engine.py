"""
UnifiedPVEngine — the single public entry point for the full pipeline.

Call engine.ingest_cycle() once per polling cycle with the raw per-string
readings. It internally runs all three modules in sequence and returns a
CycleOutput containing one StringDecision per string, a CycleSummary, and
any CloudEvent detected this cycle.

Data flow inside one ingest_cycle() call:

  raw_readings  ──► Module 1: Watchdog ──────────────────────────────────►
                              │ gap flags + AR imputation                  │
                              ▼                                            │
                    Module 1: Hampel ──► cleaned_readings                 │
                              │                spike_flags ───────────────►
                              ▼                                            │
                    Module 2: Analytics ──► features (P_norm, delta_P,    │
                                           rolling stats, energy...)       │
                              │                                            │
                              ▼                                            │
                    Module 3: Threshold ──► threshold_flags               │
                    Module 3: NPDFD     ──► npdfd_decisions + cloud_event │
                    Module 3: CUSUM     ──► cusum_decisions               │
                    Module 3: IF Scorer ──► if_scores (batch, may be None)│
                              │                                            │
                              ▼                                            │
                    Alarm Aggregator    ──► CycleOutput  ◄────────────────┘

Usage
-----
    from pv_unified_engine import UnifiedPVEngine
    from pv_unified_engine.string_registry import StringRegistry

    registry = StringRegistry.from_csv("string_schedule.csv")
    engine   = UnifiedPVEngine(registry)

    # called once per polling cycle (every ~60 s):
    output = engine.ingest_cycle(
        timestamp       = datetime.utcnow().replace(tzinfo=timezone.utc),
        raw_readings    = {
            "STR-001": {"voltage": 382.1, "current": 8.43},
            "STR-002": {"voltage": 381.6, "current": 8.51},
            ...
        },
        status_readings = {                          # Status inverters only
            "STR-D01": True,
        },
        irradiance_wm2  = 743.0,                    # optional
        t_module_c      = 61.4,                     # optional
    )

    # inspect results
    for sid, decision in output.decisions.items():
        if decision.alarm_level.value != "NORMAL":
            print(sid, decision.alarm_level.value, decision.explanation)

    # access fleet summary
    print(output.summary.n_confirmed_faults)

    # export flat records (e.g. to InfluxDB write or CSV)
    records = output.to_flat_records()
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, Optional

from .alarm_aggregator import AlarmAggregator
from .config import DEFAULT_CONFIG, EngineConfig
from .module1.hampel import HampelFilter
from .module1.watchdog import Watchdog
from .module2.analytics import AnalyticsModule
from .module3.cusum import CUSUMDetector
from .module3.isolation_forest import IsolationForestScorer
from .module3.npdfd import NPDFDEngine
from .module3.threshold import ThresholdDetector
from .output_schema import CycleOutput
from .string_registry import StringRegistry


class UnifiedPVEngine:
    """
    Stateful, streaming, real-time fault detection engine.

    One instance lives for the duration of the SCADA process. State
    (rolling windows, CUSUM accumulators, NPDFD persistence counters,
    IF training buffer) is kept in memory and updated incrementally each
    cycle. A process restart loses state; call bootstrap() to rehydrate
    from InfluxDB if needed (see influx_io.py in pv_feature_engineering).
    """

    def __init__(
        self,
        registry: StringRegistry,
        config:   EngineConfig = DEFAULT_CONFIG,
    ):
        self.registry = registry
        self.cfg      = config

        # --- Module 1 ---
        self._watchdog = Watchdog(config.module1)
        self._hampel   = HampelFilter(config.module1)

        # --- Module 2 ---
        self._analytics = AnalyticsModule(registry, config.module2)

        # --- Module 3 ---
        self._threshold = ThresholdDetector(config.module3)
        self._npdfd     = NPDFDEngine(config.module3)
        self._cusum     = CUSUMDetector(config.module3)
        self._if        = IsolationForestScorer(config.module3)

        # --- Output layer ---
        self._aggregator = AlarmAggregator()

        # Cycle counter — useful for scheduling periodic IF re-training
        self._cycle_count: int = 0

        # Optional: IF re-training interval in cycles (default: every 1440 cycles = 1 day at 1-min)
        self.if_retrain_interval: int = 1440

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest_cycle(
        self,
        timestamp:        dt.datetime,
        raw_readings:     Dict[str, dict],
        status_readings:  Optional[Dict[str, bool]] = None,
        irradiance_wm2:   Optional[float] = None,
        t_module_c:       Optional[float] = None,
    ) -> CycleOutput:
        """
        Process one polling cycle. Returns a CycleOutput with a
        StringDecision for every string in the registry.

        Parameters
        ----------
        timestamp       : UTC datetime of this cycle (already 1-min aligned
                          by the upstream resampler — do not pass raw
                          per-inverter gateway timestamps).
        raw_readings    : {string_id: {"voltage": float, "current": float}}
                          Analog strings only. Omit a string entirely if it
                          sent no data this cycle (Watchdog handles it).
        status_readings : {string_id: bool}  ON=True / OFF=False.
                          Status strings only.
        irradiance_wm2  : Optional plane-of-array irradiance (W/m²).
                          Used for the Module 2 daylight gate and PR_corr.
        t_module_c      : Optional module temperature (°C).
                          Used for PR_corr temperature correction.
        """
        self._cycle_count += 1
        status_readings = status_readings or {}

        # Merge Status status into a unified readings dict for Module 1
        all_readings = dict(raw_readings)
        for sid, on in status_readings.items():
            all_readings[sid] = {"status_on": on}

        # ── Module 1: Watchdog ─────────────────────────────────────────
        filled_readings, quality_flags = self._watchdog.process(
            timestamp=timestamp,
            readings=all_readings,
            all_string_ids=self.registry.all_ids(),
        )

        # Split back into Analog / Status streams for the Hampel filter
        thea_readings = {
            sid: v for sid, v in filled_readings.items()
            if self.registry.get(sid) and self.registry.get(sid).inverter_type == "Analog"
        }

        # ── Module 1: Hampel ───────────────────────────────────────────
        cleaned_readings, spike_flags = self._hampel.process(thea_readings)

        # Re-attach Status status readings (no Hampel for binary signals)
        for sid, on in status_readings.items():
            cleaned_readings[sid] = {"status_on": on}
            quality_flags.setdefault(sid, "ok")

        # ── Module 2: Analytics ────────────────────────────────────────
        features = self._analytics.process(
            timestamp=timestamp,
            cleaned_readings=cleaned_readings,
            quality_flags=quality_flags,
            irradiance_wm2=irradiance_wm2,
            t_module_c=t_module_c,
        )

        # Ensure every Analog string in the registry gets a feature dict entry
        # even if it produced no data this cycle (gap / never imputed).
        # Without this, the aggregator silently skips the string and the
        # alarm_timeline list goes short — shifting all subsequent indices.
        for sid in self.registry.thea_ids():
            if sid not in features:
                features[sid] = {
                    "inverter_type": "Analog",
                    "quality": quality_flags.get(sid, "gap"),
                    "P_norm": None, "delta_P": None,
                    "I_str": None, "V_str": None, "P_str": None,
                    "fleet_p_ref": None, "P_var_cv": None, "stat_mad": None,
                }

        # Stamp inverter_type onto every feature dict so Module 3 can branch
        for sid, f in features.items():
            meta = self.registry.get(sid)
            if meta and "inverter_type" not in f:
                f["inverter_type"] = meta.inverter_type

        # ── Module 3: Detectors ────────────────────────────────────────
        threshold_flags = self._threshold.check(features)
        npdfd_decisions, cloud_event = self._npdfd.process(timestamp, features)
        cusum_decisions = self._cusum.process(features)

        # IF: update buffer with clean readings; auto-train when ready;
        # periodic re-training on the retrain interval
        self._if.update_buffer(features)
        if (self._cycle_count % self.if_retrain_interval == 0
                and self._if.buffer_size >= self.cfg.module3.if_min_train_samples):
            self._if.fit()
        if_scores = self._if.score(features)

        # ── Alarm Aggregator ───────────────────────────────────────────
        return self._aggregator.aggregate(
            timestamp=timestamp,
            features=features,
            quality_flags=quality_flags,
            spike_flags=spike_flags,
            threshold_flags=threshold_flags,
            npdfd_decisions=npdfd_decisions,
            cusum_decisions=cusum_decisions,
            if_scores=if_scores,
            cloud_event=cloud_event,
            cfg=self.cfg,
        )

    def force_if_retrain(self) -> bool:
        """
        Manually trigger an Isolation Forest re-train.
        Returns True if training succeeded (buffer had enough samples).
        Useful for nightly cron job integration.
        """
        return self._if.fit()

    def reset_string(self, string_id: str) -> None:
        """
        Reset all stateful detectors for one string (e.g., after
        confirmed maintenance / hardware replacement).
        Resets: NPDFD counter, CUSUM accumulators.
        Rolling analytics window is NOT reset (it self-corrects).
        """
        if string_id in self._npdfd._states:
            self._npdfd._states[string_id].counter = 0
        self._cusum.reset(string_id)

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    @property
    def if_trained(self) -> bool:
        return self._if.is_trained

    @property
    def if_buffer_size(self) -> int:
        return self._if.buffer_size
