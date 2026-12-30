"""
pv_unified_engine
=================
Unified streaming PV fault detection engine for synthetic telemetry. Combines three modules:

  Module 1 — Data Cleaning  (Watchdog + Hampel)
  Module 2 — Analytics      (Normalization + Feature Engineering)
  Module 3 — Fault Detection (Threshold + NPDFD + CUSUM + Isolation Forest)

Quickstart
----------
    from pv_unified_engine import UnifiedPVEngine
    from pv_unified_engine.string_registry import StringRegistry

    registry = StringRegistry.from_csv("string_schedule.csv")
    engine   = UnifiedPVEngine(registry)

    output = engine.ingest_cycle(timestamp, raw_readings, status_readings)
"""

from .engine import UnifiedPVEngine
from .output_schema import AlarmLevel, CycleOutput, StringDecision, CycleSummary
from .string_registry import StringRegistry, StringMeta
from .config import EngineConfig, DEFAULT_CONFIG

__all__ = [
    "UnifiedPVEngine",
    "AlarmLevel",
    "CycleOutput",
    "StringDecision",
    "CycleSummary",
    "StringRegistry",
    "StringMeta",
    "EngineConfig",
    "DEFAULT_CONFIG",
]
