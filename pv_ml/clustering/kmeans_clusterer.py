"""
K-Means Clusterer.

Groups strings into three health classes — HEALTHY, WEAK, FAULTY —
using K-Means with k=3 on the daily aggregate feature matrix.

Auto-labelling logic
---------------------
K-Means assigns cluster IDs (0, 1, 2) with no inherent meaning.
We recover meaning by sorting cluster centroids on P_norm_mean:
  highest centroid P_norm → HEALTHY
  middle  centroid P_norm → WEAK
  lowest  centroid P_norm → FAULTY

This is physically grounded: P_norm_mean is the single most
informative aggregate signal for string health over a full day.
The other features (availability, energy_loss, delta_P, MAD, CV)
sharpen the cluster boundaries but P_norm_mean determines the
ranking. If two centroids are within 0.02 of each other on
P_norm_mean (degenerate case — e.g. only one fault on a large
fleet), the tiebreaker is availability_pct.

Why K-Means for this use case
------------------------------
K-Means is appropriate here because:
  - We know k=3 from domain knowledge (healthy / degraded / failed).
  - The feature space is low-dimensional (6 features) and dense.
  - Results are fully explainable: centroid coordinates are the
    "archetype" for each health class, readable by an engineer.
  - It runs in milliseconds on a fleet of 110 strings.

Limitation: K-Means assumes spherical, equally-sized clusters.
A fleet where 90% of strings are healthy and 2 are badly faulted
will produce a very small FAULTY cluster that K-Means may not
cleanly separate. DBSCAN (dbscan_clusterer.py) handles this better
for skewed class distributions.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ..config import ClusteringConfig


class KMeansClusterResult:
    def __init__(
        self,
        labels:       Dict[str, str],       # {string_id: "HEALTHY"|"WEAK"|"FAULTY"}
        raw_labels:   np.ndarray,           # integer cluster IDs, same order as input
        centroids_df: pd.DataFrame,         # centroid coordinates in original feature space
        inertia:      float,
        string_ids:   List[str],
        scaler:       StandardScaler,
        model:        KMeans,
        feature_names: List[str],
    ):
        self.labels        = labels
        self.raw_labels    = raw_labels
        self.centroids_df  = centroids_df
        self.inertia       = inertia
        self.string_ids    = string_ids
        self.scaler        = scaler
        self.model         = model
        self.feature_names = feature_names

    def summary(self) -> pd.DataFrame:
        """One row per string: string_id + cluster label."""
        return pd.DataFrame(
            [{"string_id": sid, "kmeans_label": lbl}
             for sid, lbl in self.labels.items()]
        )

    def cluster_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for lbl in self.labels.values():
            counts[lbl] = counts.get(lbl, 0) + 1
        return counts


class KMeansClusterer:
    def __init__(self, config: ClusteringConfig):
        self.cfg    = config
        self._scaler: Optional[StandardScaler] = None
        self._model:  Optional[KMeans]         = None
        self._last_result: Optional[KMeansClusterResult] = None

    def fit_predict(self, feature_matrix: pd.DataFrame) -> KMeansClusterResult:
        """
        Fit K-Means on the feature matrix and return labelled results.

        feature_matrix : DataFrame with string_id as index, feature
                         columns matching ClusteringConfig.features.
                         Built by FeatureMatrixBuilder.build().
        """
        feat_cols   = [c for c in self.cfg.features if c in feature_matrix.columns]
        X_raw       = feature_matrix[feat_cols].values
        string_ids  = list(feature_matrix.index)

        # Scale: StandardScaler so no single feature dominates by magnitude.
        # energy_loss_wh is in Wh (0–10,000+) while availability_pct is 0–100;
        # without scaling, K-Means would cluster almost entirely on energy_loss.
        self._scaler = StandardScaler()
        X_scaled     = self._scaler.fit_transform(X_raw)

        self._model = KMeans(
            n_clusters=self.cfg.kmeans_k,
            n_init=self.cfg.kmeans_n_init,
            max_iter=self.cfg.kmeans_max_iter,
            random_state=self.cfg.kmeans_random_state,
        )
        raw_labels = self._model.fit_predict(X_scaled)

        # Map integer cluster IDs → health labels
        labels, centroids_df = self._label_clusters(
            raw_labels, X_raw, feat_cols, string_ids
        )

        result = KMeansClusterResult(
            labels=labels,
            raw_labels=raw_labels,
            centroids_df=centroids_df,
            inertia=float(self._model.inertia_),
            string_ids=string_ids,
            scaler=self._scaler,
            model=self._model,
            feature_names=feat_cols,
        )
        self._last_result = result
        return result

    def _label_clusters(
        self,
        raw_labels:  np.ndarray,
        X_raw:       np.ndarray,
        feat_cols:   List[str],
        string_ids:  List[str],
    ) -> Tuple[Dict[str, str], pd.DataFrame]:
        """
        Sort clusters by P_norm_mean centroid (descending) and assign
        HEALTHY → WEAK → FAULTY. Tiebreak on availability_pct.
        """
        k = self.cfg.kmeans_k

        # Compute per-cluster centroid in the *original* (unscaled) space
        centroids_raw = np.zeros((k, X_raw.shape[1]))
        for c in range(k):
            mask = raw_labels == c
            if mask.any():
                centroids_raw[c] = X_raw[mask].mean(axis=0)

        centroids_df = pd.DataFrame(centroids_raw, columns=feat_cols)
        centroids_df.index.name = "cluster_id"

        # Sort by P_norm_mean descending; tiebreak on availability_pct
        p_col   = feat_cols.index("P_norm_mean") if "P_norm_mean" in feat_cols else 0
        av_col  = feat_cols.index("availability_pct") if "availability_pct" in feat_cols else 1

        sort_key = centroids_df["P_norm_mean"] * 1000 + centroids_df["availability_pct"]
        sorted_ids = sort_key.sort_values(ascending=False).index.tolist()

        health_labels = [
            self.cfg.label_healthy,
            self.cfg.label_weak,
            self.cfg.label_faulty,
        ]
        cluster_to_health = {cid: health_labels[rank]
                             for rank, cid in enumerate(sorted_ids)}
        centroids_df["health_label"] = [cluster_to_health[i] for i in range(k)]

        labels = {
            string_ids[i]: cluster_to_health[int(raw_labels[i])]
            for i in range(len(string_ids))
        }
        return labels, centroids_df

    @property
    def last_result(self) -> Optional[KMeansClusterResult]:
        return self._last_result
