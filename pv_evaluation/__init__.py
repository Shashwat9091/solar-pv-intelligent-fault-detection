"""
pv_evaluation — Phase 7: Performance Evaluation Module
=======================================================
Computes six IEC 61724-aligned KPIs from the fault decisions
produced by the Phase 6 UnifiedPVEngine.

Metrics
-------
  1. Specific Yield     kWh/kWp   (energy per installed capacity)
  2. Availability       %         (uptime fraction)
  3. Energy Loss        Wh        (fault-induced production loss)
  4. Fault Duration     min       (total downtime per string)
  5. MTBF               hours     (mean time between failures)
  6. MTTR               min       (mean time to repair)
"""

from .evaluation_module import EvaluationModule
from .fault_tracker import FaultTracker, FaultEvent
from .kpi_engine import KPIEngine, KPIResult, FleetKPIResult
from .config import EvaluationConfig, DEFAULT_CONFIG

__all__ = [
    "EvaluationModule", "FaultTracker", "FaultEvent",
    "KPIEngine", "KPIResult", "FleetKPIResult",
    "EvaluationConfig", "DEFAULT_CONFIG",
]
