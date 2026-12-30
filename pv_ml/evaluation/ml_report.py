"""
ML Evaluation Report.

Produces a structured evaluation of the Phase 9 ML module covering:

  1. Clustering quality   — Silhouette score for K-Means and DBSCAN,
                            Davies-Bouldin index, cluster size distribution.
  2. Cluster vs Phase 6   — Agreement between clustering health labels
                            and Phase 6 CONFIRMED_FAULT decisions.
                            Treated as a classification problem:
                              FAULTY cluster    ↔ Phase 6 confirmed fault
                              HEALTHY/WEAK      ↔ Phase 6 normal
                            Metrics: Precision, Recall, F1, Confusion Matrix.
  3. K-Means vs DBSCAN    — Label agreement between the two clusterers
                            (Cohen's Kappa).
  4. SHAP feature ranking — Which features most frequently drive anomaly
                            decisions across the fleet (mean |SHAP|).
  5. Centroid table       — K-Means cluster centroids in original feature
                            space (human-readable health archetypes).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    confusion_matrix,
    precision_recall_fscore_support,
    cohen_kappa_score,
)

from ..config import MLEvalConfig


class MLEvaluationReport:
    def __init__(
        self,
        # Clustering results
        feature_matrix:      pd.DataFrame,
        kmeans_labels:       Dict[str, str],
        dbscan_labels:       Dict[str, str],
        kmeans_raw:          np.ndarray,
        dbscan_raw:          np.ndarray,
        centroids_df:        pd.DataFrame,

        # Phase 6 ground truth
        phase6_fault_strings: List[str],   # strings with CONFIRMED_FAULT or FAST_FAULT

        # SHAP
        shap_explanations:   Dict[str, object],  # {string_id: SHAPExplanation}

        config:              MLEvalConfig,
    ):
        self.fm               = feature_matrix
        self.kmeans_labels    = kmeans_labels
        self.dbscan_labels    = dbscan_labels
        self.kmeans_raw       = kmeans_raw
        self.dbscan_raw       = dbscan_raw
        self.centroids_df     = centroids_df
        self.phase6_faults    = set(phase6_fault_strings)
        self.shap_expl        = shap_explanations
        self.cfg              = config

        self._compute()

    def _compute(self) -> None:
        X = self.fm.values
        sids = list(self.fm.index)

        # ── 1. Clustering quality ─────────────────────────────────────
        if len(set(self.kmeans_raw)) > 1:
            self.kmeans_silhouette = float(silhouette_score(X, self.kmeans_raw))
            self.kmeans_db_index   = float(davies_bouldin_score(X, self.kmeans_raw))
        else:
            self.kmeans_silhouette = 0.0
            self.kmeans_db_index   = 0.0

        dbscan_valid = self.dbscan_raw[self.dbscan_raw != -1]
        X_valid      = X[self.dbscan_raw != -1]
        if len(set(dbscan_valid)) > 1 and len(X_valid) > 1:
            self.dbscan_silhouette = float(silhouette_score(X_valid, dbscan_valid))
        else:
            self.dbscan_silhouette = None

        self.dbscan_n_clusters = len(set(self.dbscan_raw) - {-1})
        self.dbscan_n_noise    = int(np.sum(self.dbscan_raw == -1))

        # ── 2. Cluster vs Phase 6 agreement ──────────────────────────
        # Binary: FAULTY cluster label → predicted fault; else → normal
        y_true = [1 if s in self.phase6_faults else 0 for s in sids]
        y_pred_km = [1 if self.kmeans_labels.get(s) == "FAULTY" else 0 for s in sids]
        y_pred_db = [1 if self.dbscan_labels.get(s) == "FAULTY" else 0 for s in sids]

        def _prf(y_t, y_p):
            if sum(y_t) == 0:
                return 0.0, 0.0, 0.0
            p, r, f, _ = precision_recall_fscore_support(
                y_t, y_p, average="binary", zero_division=0
            )
            return float(p), float(r), float(f)

        self.km_precision, self.km_recall, self.km_f1 = _prf(y_true, y_pred_km)
        self.db_precision, self.db_recall, self.db_f1 = _prf(y_true, y_pred_db)
        self.km_conf_matrix = confusion_matrix(y_true, y_pred_km)
        self.db_conf_matrix = confusion_matrix(y_true, y_pred_db)

        # ── 3. K-Means vs DBSCAN agreement ───────────────────────────
        km_bin = [1 if self.kmeans_labels.get(s) == "FAULTY" else 0 for s in sids]
        db_bin = [1 if self.dbscan_labels.get(s) == "FAULTY" else 0 for s in sids]
        try:
            self.inter_clusterer_kappa = float(cohen_kappa_score(km_bin, db_bin))
        except Exception:
            self.inter_clusterer_kappa = None

        # ── 4. SHAP feature importance (mean |SHAP| across strings) ──
        self.shap_importance: Optional[pd.DataFrame] = None
        if self.shap_expl:
            rows = []
            for expl in self.shap_expl.values():
                rows.append(dict(zip(expl.feature_names, np.abs(expl.shap_values))))
            if rows:
                importance_df = pd.DataFrame(rows).mean().sort_values(ascending=False)
                self.shap_importance = importance_df.reset_index()
                self.shap_importance.columns = ["feature", "mean_abs_shap"]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def print_report(self) -> None:
        print("\n" + "═" * 62)
        print("  PHASE 9 — ML EVALUATION REPORT")
        print("═" * 62)

        print("\n  ── 1. Clustering Quality ─────────────────────────────")
        print(f"  K-Means  Silhouette Score : {self.kmeans_silhouette:.4f}"
              f"  {'✓ Good' if self.kmeans_silhouette > self.cfg.silhouette_threshold else '⚠ Low — consider re-tuning features'}")
        print(f"  K-Means  Davies-Bouldin   : {self.kmeans_db_index:.4f}"
              f"  (lower is better)")
        if self.dbscan_silhouette is not None:
            print(f"  DBSCAN   Silhouette Score : {self.dbscan_silhouette:.4f}")
        print(f"  DBSCAN   Dense clusters   : {self.dbscan_n_clusters}")
        print(f"  DBSCAN   Noise (FAULTY)   : {self.dbscan_n_noise} strings")

        print("\n  ── 2. Cluster vs Phase 6 Fault Labels ───────────────")
        print(f"  {'Method':<10} {'Precision':>10} {'Recall':>8} {'F1':>8}")
        print(f"  {'-'*9} {'-'*10} {'-'*8} {'-'*8}")
        print(f"  {'K-Means':<10} {self.km_precision:>10.3f} {self.km_recall:>8.3f} {self.km_f1:>8.3f}")
        print(f"  {'DBSCAN':<10} {self.db_precision:>10.3f} {self.db_recall:>8.3f} {self.db_f1:>8.3f}")

        print(f"\n  K-Means Confusion Matrix (rows=actual, cols=predicted):")
        print(f"  {self.km_conf_matrix}")
        print(f"  DBSCAN  Confusion Matrix:")
        print(f"  {self.db_conf_matrix}")

        print(f"\n  ── 3. Inter-Clusterer Agreement (Cohen's κ) ─────────")
        if self.inter_clusterer_kappa is not None:
            k = self.inter_clusterer_kappa
            interp = ("Almost perfect" if k > 0.80 else
                      "Substantial"    if k > 0.60 else
                      "Moderate"       if k > 0.40 else
                      "Fair"           if k > 0.20 else "Poor")
            print(f"  κ = {k:.4f}  ({interp} agreement)")

        print(f"\n  ── 4. SHAP Feature Importance (mean |SHAP|) ─────────")
        if self.shap_importance is not None:
            for _, row in self.shap_importance.iterrows():
                bar = "█" * int(row["mean_abs_shap"] * 40)
                print(f"  {row['feature']:<14} {row['mean_abs_shap']:.5f}  {bar}")
        else:
            print("  SHAP not yet computed (IF model not trained).")

        print(f"\n  ── 5. K-Means Cluster Centroids ─────────────────────")
        print(self.centroids_df.to_string(float_format=lambda x: f"{x:.4f}"))
        print("\n" + "═" * 62 + "\n")

    def to_dict(self) -> dict:
        return {
            "kmeans_silhouette":       round(self.kmeans_silhouette, 4),
            "kmeans_davies_bouldin":   round(self.kmeans_db_index, 4),
            "dbscan_silhouette":       round(self.dbscan_silhouette, 4)
                                       if self.dbscan_silhouette else None,
            "dbscan_n_clusters":       self.dbscan_n_clusters,
            "dbscan_n_noise":          self.dbscan_n_noise,
            "kmeans_precision":        round(self.km_precision, 4),
            "kmeans_recall":           round(self.km_recall, 4),
            "kmeans_f1":               round(self.km_f1, 4),
            "dbscan_precision":        round(self.db_precision, 4),
            "dbscan_recall":           round(self.db_recall, 4),
            "dbscan_f1":               round(self.db_f1, 4),
            "inter_clusterer_kappa":   round(self.inter_clusterer_kappa, 4)
                                       if self.inter_clusterer_kappa else None,
        }
