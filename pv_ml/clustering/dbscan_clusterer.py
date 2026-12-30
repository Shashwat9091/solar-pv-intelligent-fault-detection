"""
DBSCAN Clusterer.

Density-Based Spatial Clustering of Applications with Noise.

Why DBSCAN complements K-Means
--------------------------------
K-Means forces every string into one of k clusters regardless of
how far it sits from all other strings. In a real fleet where 95%
of strings are healthy and 2-3 are severely faulted, K-Means will
create a "FAULTY" cluster centred on those 2-3 strings and may
pull healthy outliers into it if they happen to be geometrically
closest. DBSCAN avoids this by not forcing cluster membership:
strings that don't belong to any dense region are labelled noise.

In our context, this is physically meaningful:
  - Core dense region      → cluster of genuinely similar strings
  - Noise point (label -1) → string whose feature profile is unlike
                             any other string on the fleet this day
                             → almost certainly FAULTY or severely degraded

This makes DBSCAN the natural second opinion after K-Means:
  - K-Means tells you "which health class does this string belong to"
  - DBSCAN tells you "is this string so unusual it doesn't fit ANY class"

Auto-labelling
--------------
Unlike K-Means (which always has exactly 3 clusters), DBSCAN produces
a variable number of clusters + noise. We label as follows:
  - The largest dense cluster (by string count) → HEALTHY
    (on a well-maintained plant, most strings cluster together)
  - Smaller dense clusters → WEAK
    (partial degradation groups: same combiner box, same orientation)
  - Noise points (label -1) → FAULTY
    (no other string looks like this one)

If DBSCAN finds only one dense cluster, all non-noise strings are
HEALTHY. If it finds no dense clusters at all (eps too small or
fleet too heterogeneous), every string is FAULTY — a signal to
re-tune eps rather than raise an alarm on the whole fleet.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from ..config import ClusteringConfig


class DBSCANClusterResult:
    def __init__(
        self,
        labels:        Dict[str, str],
        raw_labels:    np.ndarray,
        n_clusters:    int,
        n_noise:       int,
        string_ids:    List[str],
        feature_names: List[str],
    ):
        self.labels        = labels
        self.raw_labels    = raw_labels
        self.n_clusters    = n_clusters
        self.n_noise       = n_noise
        self.string_ids    = string_ids
        self.feature_names = feature_names

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"string_id": sid, "dbscan_label": lbl}
             for sid, lbl in self.labels.items()]
        )

    def noise_strings(self) -> List[str]:
        """Strings DBSCAN identified as not belonging to any cluster."""
        return [sid for sid, lbl in self.labels.items()
                if lbl == "FAULTY"]

    def cluster_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for lbl in self.labels.values():
            counts[lbl] = counts.get(lbl, 0) + 1
        return counts


class DBSCANClusterer:
    def __init__(self, config: ClusteringConfig):
        self.cfg  = config
        self._last_result: Optional[DBSCANClusterResult] = None

    def fit_predict(self, feature_matrix: pd.DataFrame) -> DBSCANClusterResult:
        """
        Run DBSCAN on the feature matrix and return health-labelled results.
        """
        feat_cols  = [c for c in self.cfg.features if c in feature_matrix.columns]
        X_raw      = feature_matrix[feat_cols].values
        string_ids = list(feature_matrix.index)

        scaler   = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)

        db = DBSCAN(
            eps=self.cfg.dbscan_eps,
            min_samples=self.cfg.dbscan_min_samples,
            metric="euclidean",
        )
        raw_labels = db.fit_predict(X_scaled)

        unique_clusters = sorted(set(raw_labels) - {-1})
        n_clusters      = len(unique_clusters)
        n_noise         = int(np.sum(raw_labels == -1))

        labels = self._label_clusters(raw_labels, X_raw, string_ids,
                                      unique_clusters, feat_cols)

        result = DBSCANClusterResult(
            labels=labels,
            raw_labels=raw_labels,
            n_clusters=n_clusters,
            n_noise=n_noise,
            string_ids=string_ids,
            feature_names=feat_cols,
        )
        self._last_result = result
        return result

    def _label_clusters(
        self,
        raw_labels:      np.ndarray,
        X_raw:           np.ndarray,
        string_ids:      List[str],
        unique_clusters: List[int],
        feat_cols:       List[str],
    ) -> Dict[str, str]:
        """
        Rank dense clusters by their mean P_norm_mean (descending):
          rank 0 (highest) → HEALTHY
          rank 1            → WEAK
          rank 2+           → FAULTY
        Noise (-1) → FAULTY always.
        """
        p_idx = feat_cols.index("P_norm_mean") if "P_norm_mean" in feat_cols else 0

        cluster_p_means = {}
        for c in unique_clusters:
            mask = raw_labels == c
            cluster_p_means[c] = float(X_raw[mask, p_idx].mean())

        sorted_clusters = sorted(cluster_p_means, key=cluster_p_means.get, reverse=True)

        health_map: Dict[int, str] = {}
        for rank, cid in enumerate(sorted_clusters):
            if rank == 0:
                health_map[cid] = self.cfg.label_healthy
            elif rank == 1:
                health_map[cid] = self.cfg.label_weak
            else:
                health_map[cid] = self.cfg.label_faulty
        health_map[-1] = self.cfg.label_noise   # noise always FAULTY

        return {
            string_ids[i]: health_map[int(raw_labels[i])]
            for i in range(len(string_ids))
        }

    @property
    def last_result(self) -> Optional[DBSCANClusterResult]:
        return self._last_result
