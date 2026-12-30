"""
Feature Matrix Builder.

Aggregates the per-cycle decisions from Phase 6 and per-string KPIs
from Phase 7 into a single feature row per string suitable for
clustering and SHAP analysis.

The ML module operates on *daily aggregates*, not individual cycles —
clustering one row per string captures the string's overall health
profile for the day rather than reacting to individual noisy readings.

Feature row schema (matches ClusteringConfig.features):
    P_norm_mean      : mean normalised power across all active cycles
    availability_pct : from Phase 7 KPIResult
    energy_loss_wh   : from Phase 7 KPIResult
    delta_P_mean     : mean cross-sectional fleet deviation
    P_var_cv_mean    : mean coefficient of variation (self-instability)
    stat_mad_mean    : mean MAD (noise level across the day)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import ClusteringConfig


class FeatureMatrixBuilder:
    def __init__(self, config: ClusteringConfig):
        self.cfg = config
        # Accumulator: {string_id: list of per-cycle dicts}
        self._cycle_buffer: Dict[str, List[dict]] = {}

    def ingest_cycle(
        self,
        string_id:   str,
        P_norm:      Optional[float],
        delta_P:     Optional[float],
        P_var_cv:    Optional[float],
        stat_mad:    Optional[float],
        data_quality: str,
    ) -> None:
        """
        Buffer one cycle's analytics features for one string.
        Call this inside the live polling loop alongside
        engine.ingest_cycle() and evaluator.ingest().
        Only "ok" and "imputed" quality cycles are buffered —
        gap cycles would bias the daily mean downward.
        """
        if data_quality not in ("ok", "imputed"):
            return
        if string_id not in self._cycle_buffer:
            self._cycle_buffer[string_id] = []
        self._cycle_buffer[string_id].append({
            "P_norm":   P_norm,
            "delta_P":  delta_P,
            "P_var_cv": P_var_cv,
            "stat_mad": stat_mad,
        })

    def build(
        self,
        kpi_results: Dict[str, object],   # {string_id: KPIResult}
    ) -> pd.DataFrame:
        """
        Build the feature matrix from buffered cycles + Phase 7 KPIs.
        Returns one row per string with columns matching self.cfg.features.
        Called once at end of day (or on demand).
        """
        rows = []
        for sid, kpi in kpi_results.items():
            cycles = self._cycle_buffer.get(sid, [])
            if not cycles:
                continue

            def mean_of(key):
                vals = [c[key] for c in cycles if c.get(key) is not None]
                return float(np.mean(vals)) if vals else 0.0

            rows.append({
                "string_id":       sid,
                "P_norm_mean":     mean_of("P_norm"),
                "availability_pct": kpi.availability_pct,
                "energy_loss_wh":  kpi.energy_loss_wh,
                "delta_P_mean":    mean_of("delta_P"),
                "P_var_cv_mean":   mean_of("P_var_cv"),
                "stat_mad_mean":   mean_of("stat_mad"),
            })

        df = pd.DataFrame(rows).set_index("string_id")
        # Replace any NaN introduced by missing feature fields with 0
        return df.fillna(0.0)

    def reset(self) -> None:
        """Reset the cycle buffer at the start of a new operating day."""
        self._cycle_buffer.clear()

    @property
    def n_strings_buffered(self) -> int:
        return len(self._cycle_buffer)
