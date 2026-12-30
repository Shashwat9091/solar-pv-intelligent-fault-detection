"""
SHAP Explainer — Explainable AI for fault decisions.

Answers two distinct questions:

  Q1 — "Why did the Isolation Forest flag this string?"
       Uses TreeExplainer on the sklearn IsolationForest model
       (fast, exact SHAP values for tree ensembles).
       Feature vector: [P_norm, delta_P, P_var_cv, stat_mad, V_str, I_str]
       Output: per-feature SHAP value showing which variable pushed
       the anomaly score above the threshold.

  Q2 — "Why did NPDFD confirm a fault on this string?"
       NPDFD is a rule-based engine, not an ML model. We apply a
       lightweight rule-attribution approach: decompose the
       persistence gate decision into the contributing signals
       (delta_P magnitude, persistence count, fleet fraction) and
       express them as signed attributions in the same format as
       SHAP values so the dashboard can display them uniformly.
       This is not mathematically SHAP — it is a *SHAP-style*
       attribution for a deterministic rule engine, clearly labelled.

Design note on TreeExplainer vs KernelExplainer
-------------------------------------------------
sklearn's IsolationForest is a tree ensemble. SHAP's TreeExplainer
handles tree models natively in O(TLD) time (T trees, L leaves,
D depth) — far faster than KernelExplainer's model-agnostic
O(N²) approximation. We use TreeExplainer for IF and a simple
manual attribution for NPDFD rules.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import SHAPConfig


class SHAPExplanation:
    """SHAP values + metadata for one string."""

    def __init__(
        self,
        string_id:      str,
        feature_names:  List[str],
        shap_values:    np.ndarray,     # shape (n_features,)
        feature_values: np.ndarray,     # shape (n_features,) — actual values
        base_value:     float,          # model expected value
        predicted_score: float,         # IF anomaly score for this string
        source:         str,            # "isolation_forest" | "npdfd_attribution"
    ):
        self.string_id       = string_id
        self.feature_names   = feature_names
        self.shap_values     = shap_values
        self.feature_values  = feature_values
        self.base_value      = base_value
        self.predicted_score = predicted_score
        self.source          = source

    def top_contributors(self, n: int = 3) -> List[Tuple[str, float, float]]:
        """
        Return the top-n features by absolute SHAP value.
        Each entry: (feature_name, shap_value, actual_feature_value).
        Positive SHAP → this feature pushed the score toward anomaly.
        Negative SHAP → this feature pulled the score toward normal.
        """
        order = np.argsort(np.abs(self.shap_values))[::-1][:n]
        return [
            (self.feature_names[i], float(self.shap_values[i]),
             float(self.feature_values[i]))
            for i in order
        ]

    def plain_english(self) -> str:
        """
        One-sentence human-readable explanation of the top contributor.
        Written to be readable by a plant engineer, not a data scientist.
        """
        tops = self.top_contributors(n=1)
        if not tops:
            return "No dominant feature identified."
        feat, shap_val, feat_val = tops[0]

        direction = "above" if shap_val > 0 else "below"
        magnitude = abs(shap_val)

        descriptions = {
            "P_norm":   f"normalised power ({feat_val:.3f}) is significantly "
                        f"{direction} the anomaly boundary",
            "delta_P":  f"deviation from fleet median (δP={feat_val:.3f}) is "
                        f"the primary driver — string is underperforming peers",
            "P_var_cv": f"power variability (CV={feat_val:.3f}) is unusually "
                        f"{'high' if shap_val > 0 else 'low'} — "
                        f"{'intermittent connection issue suspected' if shap_val > 0 else 'unusually stable'}",
            "stat_mad": f"MAD noise level ({feat_val:.4f}) is "
                        f"{'elevated' if shap_val > 0 else 'suppressed'} relative to fleet",
            "V_str":    f"string voltage ({feat_val:.1f}V) is anomalous — "
                        f"possible cell mismatch or bypass diode fault",
            "I_str":    f"string current ({feat_val:.2f}A) is the primary signal — "
                        f"{'below' if shap_val > 0 else 'above'} expected range",
        }
        desc = descriptions.get(feat, f"{feat} value ({feat_val:.3f}) is anomalous")
        return f"Primary driver: {desc} (SHAP={shap_val:+.3f})."

    def to_dict(self) -> dict:
        return {
            "string_id":       self.string_id,
            "source":          self.source,
            "predicted_score": round(self.predicted_score, 4),
            "base_value":      round(self.base_value, 4),
            **{f"shap_{n}": round(float(v), 5)
               for n, v in zip(self.feature_names, self.shap_values)},
            **{f"val_{n}": round(float(v), 4)
               for n, v in zip(self.feature_names, self.feature_values)},
        }


class SHAPExplainer:
    def __init__(self, config: SHAPConfig):
        self.cfg    = config
        self._if_explainer = None
        self._if_background: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Isolation Forest explainer
    # ------------------------------------------------------------------

    def fit_if_explainer(self, if_model, X_background: np.ndarray) -> None:
        """
        Build a TreeExplainer for the given IsolationForest model.
        X_background: a sample of normal-operation feature vectors
                      (shape: n_samples × n_features).
        Call this once after the IF model is (re-)trained.
        """
        import shap
        n = min(self.cfg.background_samples, len(X_background))
        self._if_background = X_background[:n]
        # TreeExplainer is exact and fast for sklearn tree ensembles
        self._if_explainer = shap.TreeExplainer(
            if_model,
            data=self._if_background,
            feature_perturbation="interventional",
        )

    def explain_if(
        self,
        string_ids:     List[str],
        X:              np.ndarray,     # shape (n_strings, n_features)
        if_scores:      Dict[str, float],
    ) -> Dict[str, SHAPExplanation]:
        """
        Compute SHAP values for the Isolation Forest decision on each string.
        Returns {string_id: SHAPExplanation}.
        Only explains strings whose if_score is not None.
        """
        if self._if_explainer is None:
            return {}

        import shap
        feature_names = list(self.cfg.if_feature_names)
        results: Dict[str, SHAPExplanation] = {}

        n = min(len(string_ids), self.cfg.max_explain)
        shap_vals = self._if_explainer.shap_values(X[:n])
        base_val  = float(self._if_explainer.expected_value
                          if hasattr(self._if_explainer, "expected_value")
                          else 0.0)

        for i, sid in enumerate(string_ids[:n]):
            score = if_scores.get(sid)
            if score is None:
                continue
            results[sid] = SHAPExplanation(
                string_id=sid,
                feature_names=feature_names,
                shap_values=shap_vals[i],
                feature_values=X[i],
                base_value=base_val,
                predicted_score=score,
                source="isolation_forest",
            )
        return results

    # ------------------------------------------------------------------
    # NPDFD rule attribution (SHAP-style, rule-based)
    # ------------------------------------------------------------------

    def explain_npdfd(
        self,
        string_id:       str,
        delta_P:         float,
        npdfd_counter:   int,
        persistence_w:   int,
        fleet_fraction:  float,
        tau_fleet:       float,
        theta:           float,
    ) -> SHAPExplanation:
        """
        Produce a SHAP-style attribution for an NPDFD CONFIRMED_FAULT.

        Attribution logic:
          The NPDFD decision is the product of three conditions:
            A) delta_P > theta          (deviation is large enough)
            B) counter >= W             (sustained for W cycles)
            C) fleet_fraction < tau     (not a cloud event)

          We attribute the "fault score" (0–1) to each condition
          proportionally to how far it is from its threshold:
            shap_delta_P  ∝ (delta_P - theta) / theta
            shap_counter  ∝ (counter - W) / W   [clamped at 0 for incomplete]
            shap_fleet    ∝ (tau - fleet_fraction) / tau
          Normalised so they sum to 1.0 (the confirmed fault signal).
        """
        contrib_delta   = max(0.0, (delta_P - theta) / theta)
        contrib_counter = max(0.0, (npdfd_counter - persistence_w) / max(persistence_w, 1))
        contrib_fleet   = max(0.0, (tau_fleet - fleet_fraction) / max(tau_fleet, 1e-6))

        total = contrib_delta + contrib_counter + contrib_fleet + 1e-9
        sv_delta   = contrib_delta   / total
        sv_counter = contrib_counter / total
        sv_fleet   = contrib_fleet   / total

        feature_names  = ["delta_P", "persistence_cycles", "fleet_fraction_NOT_flagged"]
        shap_values    = np.array([sv_delta, sv_counter, sv_fleet])
        feature_values = np.array([delta_P, float(npdfd_counter), 1.0 - fleet_fraction])

        return SHAPExplanation(
            string_id=string_id,
            feature_names=feature_names,
            shap_values=shap_values,
            feature_values=feature_values,
            base_value=0.0,
            predicted_score=1.0,
            source="npdfd_attribution",
        )
