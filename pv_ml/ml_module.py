"""
MLModule — Phase 9 plug-in for the unified pipeline.

Sits alongside Phase 6 (UnifiedPVEngine) and Phase 7 (EvaluationModule).
Ingests the same CycleOutput stream and produces:
  - Daily cluster labels  (K-Means + DBSCAN)
  - SHAP explanations     for every flagged string
  - ML Evaluation Report  comparing clusters vs Phase 6 decisions

Usage
-----
    engine    = UnifiedPVEngine(registry)
    evaluator = EvaluationModule(registry)
    ml        = MLModule(registry)

    for each cycle:
        output = engine.ingest_cycle(timestamp, raw_readings, ...)
        evaluator.ingest(output)
        ml.ingest_cycle(output)            # buffers features

    # End of day (or on demand):
    kpi_result   = evaluator.compute_kpis()
    ml_result    = ml.run(kpi_result, engine)
    ml_result.report.print_report()
    ml_result.plot_all("demo_output/")
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .clustering.kmeans_clusterer import KMeansClusterer, KMeansClusterResult
from .clustering.dbscan_clusterer import DBSCANClusterer, DBSCANClusterResult
from .config import DEFAULT_ML_CONFIG, MLConfig
from .evaluation.ml_report import MLEvaluationReport
from .explainability.shap_explainer import SHAPExplainer, SHAPExplanation
from .feature_matrix import FeatureMatrixBuilder


@dataclass
class MLResult:
    feature_matrix:   pd.DataFrame
    kmeans:           KMeansClusterResult
    dbscan:           DBSCANClusterResult
    shap_if:          Dict[str, SHAPExplanation]
    shap_npdfd:       Dict[str, SHAPExplanation]
    report:           MLEvaluationReport
    combined_labels:  pd.DataFrame    # string_id | kmeans | dbscan | phase6_fault | if_score

    def to_csv(self, path: str) -> None:
        self.combined_labels.to_csv(path, index=False)

    def shap_to_csv(self, path: str) -> None:
        rows = [e.to_dict() for e in {**self.shap_if, **self.shap_npdfd}.values()]
        if rows:
            pd.DataFrame(rows).to_csv(path, index=False)

    def plot_all(self, output_dir: str = "demo_output") -> None:
        """Generate and save all ML visualisation plots."""
        os.makedirs(output_dir, exist_ok=True)
        _plot_cluster_scatter(self, output_dir)
        _plot_shap_summary(self, output_dir)
        _plot_evaluation_bars(self, output_dir)
        _plot_label_heatmap(self, output_dir)


class MLModule:
    def __init__(
        self,
        registry,
        config: MLConfig = DEFAULT_ML_CONFIG,
    ):
        self.registry  = registry
        self.cfg       = config
        self._builder  = FeatureMatrixBuilder(config.clustering)
        self._kmeans   = KMeansClusterer(config.clustering)
        self._dbscan   = DBSCANClusterer(config.clustering)
        self._shap     = SHAPExplainer(config.shap)
        self._if_X:    Optional[np.ndarray] = None   # last IF feature matrix
        self._if_sids: Optional[List[str]]  = None

    def ingest_cycle(self, cycle_output) -> None:
        """
        Buffer per-cycle analytics features from one CycleOutput.
        Call this each polling cycle alongside evaluator.ingest().
        """
        # P_var_cv and stat_mad aren't on StringDecision — derive proxies
        # from what IS available: P_norm variability can be approximated
        # from the fleet std captured in the summary, and MAD from delta_P.
        fleet_std = cycle_output.summary.fleet_p_norm_std or 0.0

        for sid, dec in cycle_output.decisions.items():
            if dec.inverter_type == "Status":
                continue
            # Approximate CV from fleet std scaled by string's own P_norm
            cv_proxy  = (fleet_std / dec.P_norm) if (dec.P_norm and dec.P_norm > 0.05) else None
            # MAD proxy: |delta_P| is a single-cycle absolute deviation from median
            mad_proxy = abs(dec.delta_P) if dec.delta_P is not None else None

            self._builder.ingest_cycle(
                string_id=sid,
                P_norm=dec.P_norm,
                delta_P=dec.delta_P,
                P_var_cv=cv_proxy,
                stat_mad=mad_proxy,
                data_quality=dec.data_quality,
            )

    def run(
        self,
        kpi_result,          # FleetKPIResult from EvaluationModule
        engine=None,         # UnifiedPVEngine (to access the IF model)
        as_of: Optional[dt.datetime] = None,
    ) -> MLResult:
        """
        Run the full ML pipeline on today's accumulated data.
        Call once at end of day (or any time sufficient data is buffered).
        """
        # ── Feature matrix ────────────────────────────────────────────
        fm = self._builder.build(kpi_result.string_results)
        if fm.empty:
            raise RuntimeError(
                "Feature matrix is empty — no cycle data buffered yet. "
                "Call ml.ingest_cycle() each polling cycle."
            )

        # ── Clustering ────────────────────────────────────────────────
        km_result = self._kmeans.fit_predict(fm)
        db_result = self._dbscan.fit_predict(fm)

        # ── SHAP for Isolation Forest ─────────────────────────────────
        shap_if: Dict[str, SHAPExplanation] = {}
        if engine is not None and engine.if_trained:
            # Extract the raw IF feature matrix in the same column order
            # as the engine's IF feature list
            if_feats = list(engine.cfg.module3.if_features)
            if_rows  = []
            if_sids  = []
            for sid, dec in kpi_result.string_results.items():
                # Build the IF feature vector from KPIResult fields
                row = self._build_if_vector(sid, if_feats, kpi_result)
                if row is not None:
                    if_rows.append(row)
                    if_sids.append(sid)

            if if_rows:
                X_if = np.array(if_rows)
                self._if_X    = X_if
                self._if_sids = if_sids
                # Fit SHAP explainer against the IF model from the engine
                if_model    = engine._if._model
                if_scaler   = engine._if._scaler
                X_scaled    = if_scaler.transform(X_if)
                self._shap.fit_if_explainer(if_model, X_scaled)
                if_scores = {
                    sid: engine._if.score({sid: self._make_if_feat_dict(
                        sid, if_feats, kpi_result)}
                    ).get(sid)
                    for sid in if_sids
                }
                shap_if = self._shap.explain_if(if_sids, X_scaled, if_scores)

        # ── SHAP-style attribution for NPDFD ─────────────────────────
        shap_npdfd: Dict[str, SHAPExplanation] = {}
        phase6_faults = []
        for sid, dec_kpi in kpi_result.string_results.items():
            if dec_kpi.n_fault_events > 0:
                phase6_faults.append(sid)

        # Phase 6 ground truth: a string is genuinely faulty if it has
        # significant energy loss (> 50 Wh) — this filters out the
        # spurious single-cycle CUSUM trips on healthy strings which
        # produce near-zero energy loss but non-zero event count.
        phase6_faults = [
            sid for sid, kpi in kpi_result.string_results.items()
            if kpi.n_fault_events > 0 and kpi.energy_loss_wh > 50.0
        ]

        # For each faulted string, produce a NPDFD attribution
        # using the KPI data as a proxy for the NPDFD state
        for sid in phase6_faults:
            kpi = kpi_result.string_results[sid]
            fm_row = fm.loc[sid] if sid in fm.index else None
            if fm_row is None:
                continue
            delta_P = float(fm_row.get("delta_P_mean", 0.0))
            avail   = kpi.availability_pct / 100.0
            # Approximate persistence = (1 - avail) * total_cycles
            approx_cycles = int((1 - avail) * kpi.n_fault_events * 5)
            shap_npdfd[sid] = self._shap.explain_npdfd(
                string_id=sid,
                delta_P=delta_P,
                npdfd_counter=max(approx_cycles, 5),
                persistence_w=5,
                fleet_fraction=0.1,   # not cloud-suppressed
                tau_fleet=0.4,
                theta=0.15,
            )

        # ── Combined label table ──────────────────────────────────────
        rows = []
        for sid in fm.index:
            rows.append({
                "string_id":    sid,
                "kmeans_label": km_result.labels.get(sid, "UNKNOWN"),
                "dbscan_label": db_result.labels.get(sid, "UNKNOWN"),
                "phase6_fault": sid in phase6_faults,
                "if_score":     engine._if.score(
                    {sid: {"inverter_type": "Analog", "quality": "ok",
                           "P_norm": fm.loc[sid, "P_norm_mean"],
                           "delta_P": fm.loc[sid, "delta_P_mean"],
                           "P_var_cv": fm.loc[sid, "P_var_cv_mean"],
                           "stat_mad": fm.loc[sid, "stat_mad_mean"],
                           "V_str": 380.0, "I_str": 8.0}}
                ).get(sid) if engine and engine.if_trained else None,
            })
        combined = pd.DataFrame(rows)

        # ── ML Evaluation Report ──────────────────────────────────────
        report = MLEvaluationReport(
            feature_matrix=fm,
            kmeans_labels=km_result.labels,
            dbscan_labels=db_result.labels,
            kmeans_raw=km_result.raw_labels,
            dbscan_raw=db_result.raw_labels,
            centroids_df=km_result.centroids_df,
            phase6_fault_strings=phase6_faults,
            shap_explanations={**shap_if, **shap_npdfd},
            config=self.cfg.evaluation,
        )

        return MLResult(
            feature_matrix=fm,
            kmeans=km_result,
            dbscan=db_result,
            shap_if=shap_if,
            shap_npdfd=shap_npdfd,
            report=report,
            combined_labels=combined,
        )

    def reset_day(self) -> None:
        self._builder.reset()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_if_vector(self, sid, if_feats, kpi_result) -> Optional[np.ndarray]:
        kpi = kpi_result.string_results.get(sid)
        if kpi is None:
            return None
        fm = self._builder._cycle_buffer.get(sid, [])
        def mean_of(key):
            v = [c[key] for c in fm if c.get(key) is not None]
            return float(np.mean(v)) if v else 0.0

        lookup = {
            "P_norm":   mean_of("P_norm"),
            "delta_P":  mean_of("delta_P"),
            "P_var_cv": mean_of("P_var_cv"),
            "stat_mad": mean_of("stat_mad"),
            "V_str":    380.0,
            "I_str":    mean_of("P_norm") * (kpi.p_rated_w or 5000) / 400.0,
        }
        try:
            return np.array([lookup[f] for f in if_feats], dtype=float)
        except KeyError:
            return None

    def _make_if_feat_dict(self, sid, if_feats, kpi_result) -> dict:
        kpi = kpi_result.string_results.get(sid)
        fm  = self._builder._cycle_buffer.get(sid, [])
        def mean_of(key):
            v = [c[key] for c in fm if c.get(key) is not None]
            return float(np.mean(v)) if v else 0.0
        return {
            "inverter_type": "Analog",
            "quality": "ok",
            "P_norm":   mean_of("P_norm"),
            "delta_P":  mean_of("delta_P"),
            "P_var_cv": mean_of("P_var_cv"),
            "stat_mad": mean_of("stat_mad"),
            "V_str":    380.0,
            "I_str":    mean_of("P_norm") * ((kpi.p_rated_w if kpi else None) or 5000) / 400.0,
        }


# ------------------------------------------------------------------
# Plot helpers (kept outside MLModule to keep the class focused)
# ------------------------------------------------------------------

def _plot_cluster_scatter(result: MLResult, out: str) -> None:
    import matplotlib.pyplot as plt

    fm   = result.feature_matrix
    sids = list(fm.index)
    x    = fm["P_norm_mean"].values
    y    = fm["delta_P_mean"].values

    color_map = {"HEALTHY": "#43a047", "WEAK": "#fb8c00", "FAULTY": "#e53935"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase 9 — String Health Clustering", fontsize=12)

    for ax, labels, title in zip(
        axes,
        [result.kmeans.labels, result.dbscan.labels],
        ["K-Means (k=3)", "DBSCAN"],
    ):
        colors = [color_map.get(labels.get(s, "WEAK"), "grey") for s in sids]
        ax.scatter(x, y, c=colors, s=80, edgecolors="white", linewidths=0.5, zorder=3)
        for i, sid in enumerate(sids):
            ax.annotate(sid, (x[i], y[i]), fontsize=6, ha="left",
                        xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("P_norm mean (daily average normalised power)", fontsize=9)
        ax.set_ylabel("delta_P mean (avg fleet deviation)", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()   # higher delta_P = more deviant = further down
        ax.grid(alpha=0.3)
        for label, col in color_map.items():
            ax.scatter([], [], c=col, label=label, s=60)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out, "ml_cluster_scatter.png"), dpi=140)
    plt.close(fig)
    print(f"  Wrote {out}/ml_cluster_scatter.png")


def _plot_shap_summary(result: MLResult, out: str) -> None:
    import matplotlib.pyplot as plt

    all_expl = {**result.shap_if, **result.shap_npdfd}
    if not all_expl:
        return

    # Group explanations by source for separate subplots
    if_expl    = {k: v for k, v in all_expl.items() if v.source == "isolation_forest"}
    npdfd_expl = {k: v for k, v in all_expl.items() if v.source == "npdfd_attribution"}

    n_panels = (1 if if_expl else 0) + (1 if npdfd_expl else 0)
    if n_panels == 0:
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    fig.suptitle("Phase 9 — SHAP Feature Attribution (mean |SHAP|)", fontsize=12)

    panel = 0
    for expl_group, title in [
        (if_expl,    "Isolation Forest"),
        (npdfd_expl, "NPDFD Rule Attribution"),
    ]:
        if not expl_group:
            continue
        ax = axes[panel]
        panel += 1

        # Compute mean absolute SHAP per feature
        feat_names = list(next(iter(expl_group.values())).feature_names)
        matrix     = np.array([e.shap_values for e in expl_group.values()])
        mean_abs   = np.abs(matrix).mean(axis=0)
        order      = np.argsort(mean_abs)

        colors = ["#e53935" if v > 0 else "#1e88e5"
                  for v in matrix.mean(axis=0)[order]]
        ax.barh([feat_names[i] for i in order], mean_abs[order],
                color=colors, edgecolor="white")
        ax.set_xlabel("Mean |SHAP value|", fontsize=9)
        ax.set_title(f"{title}\n({len(expl_group)} strings explained)", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out, "ml_shap_summary.png"), dpi=140)
    plt.close(fig)
    print(f"  Wrote {out}/ml_shap_summary.png")


def _plot_evaluation_bars(result: MLResult, out: str) -> None:
    import matplotlib.pyplot as plt

    metrics   = ["Precision", "Recall", "F1"]
    km_vals   = [result.report.km_precision, result.report.km_recall, result.report.km_f1]
    db_vals   = [result.report.db_precision, result.report.db_recall, result.report.db_f1]

    x   = np.arange(len(metrics))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - w/2, km_vals, w, label="K-Means",  color="#1e88e5", alpha=0.85)
    ax.bar(x + w/2, db_vals, w, label="DBSCAN",   color="#43a047", alpha=0.85)

    for i, (km, db) in enumerate(zip(km_vals, db_vals)):
        ax.text(i - w/2, km + 0.02, f"{km:.2f}", ha="center", fontsize=8)
        ax.text(i + w/2, db + 0.02, f"{db:.2f}", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Cluster vs Phase 6 Fault Labels — Precision / Recall / F1", fontsize=10)
    ax.legend(fontsize=9)
    sil_text = (f"K-Means Silhouette: {result.report.kmeans_silhouette:.3f}   "
                f"κ (agreement): {result.report.inter_clusterer_kappa:.3f}"
                if result.report.inter_clusterer_kappa else "")
    ax.set_xlabel(sil_text, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ml_eval_bars.png"), dpi=140)
    plt.close(fig)
    print(f"  Wrote {out}/ml_eval_bars.png")


def _plot_label_heatmap(result: MLResult, out: str) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    df   = result.combined_labels.copy()
    sids = list(df["string_id"])

    label_int = {"HEALTHY": 0, "WEAK": 1, "FAULTY": 2, "UNKNOWN": 1}
    km_row = [label_int.get(df.loc[i, "kmeans_label"], 1) for i in range(len(df))]
    db_row = [label_int.get(df.loc[i, "dbscan_label"], 1) for i in range(len(df))]
    p6_row = [2 if df.loc[i, "phase6_fault"] else 0 for i in range(len(df))]

    matrix = np.array([km_row, db_row, p6_row])
    cmap   = mcolors.ListedColormap(["#43a047", "#fb8c00", "#e53935"])

    fig, ax = plt.subplots(figsize=(max(10, len(sids) * 0.55), 3.5))
    ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=2)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["K-Means", "DBSCAN", "Phase 6\nFault"], fontsize=9)
    ax.set_xticks(range(len(sids)))
    ax.set_xticklabels(sids, rotation=45, ha="right", fontsize=7)
    ax.set_title("Health Label Comparison: K-Means vs DBSCAN vs Phase 6", fontsize=10)

    from matplotlib.patches import Patch
    legend = [Patch(color="#43a047", label="HEALTHY"),
              Patch(color="#fb8c00", label="WEAK"),
              Patch(color="#e53935", label="FAULTY")]
    ax.legend(handles=legend, loc="upper right", fontsize=8, bbox_to_anchor=(1.12, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ml_label_heatmap.png"), dpi=140,
                bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out}/ml_label_heatmap.png")
