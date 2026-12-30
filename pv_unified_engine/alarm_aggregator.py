"""
Alarm Aggregator.

Takes the raw boolean/score outputs from all Module 3 detectors and
produces one final AlarmLevel per string, plus a human-readable
explanation of exactly which signals fired and why.

Priority hierarchy (highest to lowest):
  1. DATA_GAP        — features unreliable; treat as potential fault
  2. CONFIRMED_FAULT — NPDFD persistence gate satisfied
  3. FAST_FAULT      — threshold breach OR CUSUM lower alarm
  4. RISK_FLAG       — Isolation Forest score elevated; no hard rule
  5. CLOUD_EVENT     — transient filter suppressed (informational)
  6. NORMAL

The explanation string is deliberately written in plain language so a
plant operator can read it without opening the source code.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, Optional, Tuple

from .output_schema import AlarmLevel, CloudEvent, CycleSummary, CycleOutput, StringDecision


class AlarmAggregator:

    def aggregate(
        self,
        timestamp: dt.datetime,
        features: Dict[str, dict],
        quality_flags: Dict[str, str],
        spike_flags: Dict[str, bool],
        threshold_flags: Dict[str, bool],
        npdfd_decisions: Dict[str, Tuple[bool, int]],
        cusum_decisions: Dict[str, Tuple[bool, bool, float, float]],
        if_scores: Dict[str, Optional[float]],
        cloud_event: Optional[CloudEvent],
        cfg,
    ) -> CycleOutput:
        """
        Combine all signals into one CycleOutput per cycle.
        """
        decisions: Dict[str, StringDecision] = {}

        for sid, f in features.items():
            inv_type  = f.get("inverter_type", "Analog")
            quality   = quality_flags.get(sid, "ok")
            P_norm    = f.get("P_norm")
            delta_P   = f.get("delta_P")

            # Status strings — binary only, no fault logic applicable
            if inv_type == "Status":
                status  = f.get("status_on")
                fref    = None
                # Try to find fleet reference to confirm daylight
                for other_f in features.values():
                    if other_f.get("fleet_p_ref") is not None:
                        fref = other_f["fleet_p_ref"]
                        break
                daylight = fref is not None and fref > cfg.module3.p_norm_floor
                if not daylight:
                    alarm = AlarmLevel.NORMAL
                    expl  = "Status inverter: pre-dawn / low irradiance — OFF expected."
                elif status:
                    alarm = AlarmLevel.NORMAL
                    expl  = "Status inverter ON."
                else:
                    alarm = AlarmLevel.FAST_FAULT
                    expl  = "Status inverter reporting OFF during daylight."
                decisions[sid] = StringDecision(
                    timestamp=timestamp, string_id=sid,
                    inverter_type="Status", alarm_level=alarm,
                    P_norm=None, delta_P=None,
                    data_quality="binary_only",
                    explanation=expl,
                )
                continue

            # --- Gather per-signal booleans ---
            is_gap       = quality == "gap"
            is_spike     = spike_flags.get(sid, False)
            is_threshold = threshold_flags.get(sid, False)

            npdfd_confirmed, npdfd_counter = npdfd_decisions.get(sid, (False, 0))
            cusum_lower, cusum_upper, c_lower, c_upper = cusum_decisions.get(
                sid, (False, False, 0.0, 0.0)
            )
            if_score = if_scores.get(sid)
            if_risk  = if_score is not None and if_score >= cfg.module3.if_score_threshold
            was_cloud_suppressed = cloud_event is not None

            # --- Determine alarm level (priority cascade) ---
            signals = []
            alarm   = AlarmLevel.NORMAL

            if is_gap:
                alarm = AlarmLevel.DATA_GAP
                signals.append("data_gap")
            elif npdfd_confirmed:
                alarm = AlarmLevel.CONFIRMED_FAULT
                signals.append("npdfd_confirmed")
            elif is_threshold:
                alarm = AlarmLevel.FAST_FAULT
                signals.append("threshold_breach")
            elif cusum_lower:
                alarm = AlarmLevel.FAST_FAULT
                signals.append("cusum_lower_alarm")
            elif if_risk:
                alarm = AlarmLevel.RISK_FLAG
                signals.append("if_risk")
            elif was_cloud_suppressed:
                alarm = AlarmLevel.CLOUD_EVENT
                signals.append("cloud_suppressed")

            if is_spike and alarm == AlarmLevel.NORMAL:
                alarm = AlarmLevel.RISK_FLAG
                signals.append("hampel_spike")

            # --- Build explanation ---
            parts = []
            if is_gap:
                parts.append("Data gap exceeds 2× nominal cycle — reading unreliable.")
            if is_threshold:
                parts.append(
                    f"Current below floor ({cfg.module3.current_floor_a}A) during daylight."
                )
            if npdfd_confirmed:
                parts.append(
                    f"NPDFD: δP={delta_P:.3f} sustained for {npdfd_counter} consecutive cycles "
                    f"(threshold θ={cfg.module3.npdfd_theta}, gate W={cfg.module3.npdfd_persistence_w})."
                )
            elif npdfd_counter > 0:
                dp_str = f"{delta_P:.3f}" if delta_P is not None else "N/A"
                parts.append(
                    f"NPDFD: candidate for {npdfd_counter}/{cfg.module3.npdfd_persistence_w} "
                    f"cycles (δP={dp_str})."
                )
            if cusum_lower:
                parts.append(
                    f"CUSUM: lower statistic crossed h={cfg.module3.cusum_h} "
                    f"(cumulative evidence of sustained output drop)."
                )
            if cusum_upper:
                parts.append("CUSUM: upper alarm — recovery / reconnection detected.")
            if if_risk:
                parts.append(
                    f"Isolation Forest: anomaly score={if_score:.3f} "
                    f"(threshold={cfg.module3.if_score_threshold}). "
                    "Multivariate feature combination is unusual — review manually."
                )
            if is_spike:
                parts.append("Hampel: communication spike detected this cycle.")
            if was_cloud_suppressed and alarm == AlarmLevel.CLOUD_EVENT:
                parts.append(
                    f"Cloud event: {cloud_event.fraction_flagged:.0%} of fleet flagged "
                    "simultaneously — weather transient, not hardware."
                )
            if not parts:
                parts.append("All signals within normal bounds.")

            decisions[sid] = StringDecision(
                timestamp=timestamp,
                string_id=sid,
                inverter_type=inv_type,
                alarm_level=alarm,
                signal_threshold=is_threshold,
                signal_hampel_spike=is_spike,
                signal_npdfd=npdfd_confirmed,
                signal_cusum=cusum_lower,
                signal_if_risk=if_risk,
                cloud_suppressed=was_cloud_suppressed,
                P_norm=P_norm,
                delta_P=delta_P,
                cusum_score=c_lower,
                if_score=if_score,
                npdfd_counter=npdfd_counter,
                explanation=" | ".join(parts),
                data_quality=quality,
            )

        # --- Cycle summary ---
        n_confirmed = sum(1 for d in decisions.values() if d.alarm_level == AlarmLevel.CONFIRMED_FAULT)
        n_fast      = sum(1 for d in decisions.values() if d.alarm_level == AlarmLevel.FAST_FAULT)
        n_risk      = sum(1 for d in decisions.values() if d.alarm_level == AlarmLevel.RISK_FLAG)
        n_gap       = sum(1 for d in decisions.values() if d.alarm_level == AlarmLevel.DATA_GAP)

        p_norms = [d.P_norm for d in decisions.values() if d.P_norm is not None]
        import numpy as np
        summary = CycleSummary(
            timestamp=timestamp,
            n_active_strings=len([d for d in decisions.values() if d.data_quality != "gap"]),
            fleet_p_norm_median=float(np.median(p_norms)) if p_norms else None,
            fleet_p_norm_std=float(np.std(p_norms)) if p_norms else None,
            n_confirmed_faults=n_confirmed,
            n_fast_faults=n_fast,
            n_risk_flags=n_risk,
            n_data_gaps=n_gap,
            cloud_event=cloud_event,
        )

        return CycleOutput(summary=summary, decisions=decisions)
