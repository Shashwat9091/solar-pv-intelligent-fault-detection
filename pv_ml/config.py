"""
Configuration for Phase 9 — ML & Data Science Module.

All clustering, SHAP, and evaluation parameters in one place.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class ClusteringConfig:
    # --- Shared feature set ---
    # These are the per-string aggregate features extracted from
    # one operating day's KPI + feature engineering output.
    # Must be available in the feature matrix passed to both clusterers.
    features: Tuple[str, ...] = (
        "P_norm_mean",        # average normalised power across the day
        "availability_pct",   # % of cycles not in fault state
        "energy_loss_wh",     # fault-induced energy loss
        "delta_P_mean",       # average fleet deviation
        "P_var_cv_mean",      # average self-variability (instability)
        "stat_mad_mean",      # average MAD (noise level)
    )

    # --- K-Means ---
    # k=3 maps directly to the three string health classes.
    # Changing this requires re-labelling logic in cluster_labeler.py.
    kmeans_k: int = 3
    kmeans_random_state: int = 42
    kmeans_n_init: int = 20        # more inits → more stable result
    kmeans_max_iter: int = 500

    # --- DBSCAN ---
    # eps: neighbourhood radius in feature space (after StandardScaler).
    # Start at 0.8; reduce to tighten clusters (more noise points).
    dbscan_eps: float = 0.8
    # min_samples: minimum points to form a dense core region.
    # With ~110 strings, 3–5 is appropriate.
    dbscan_min_samples: int = 3

    # --- Cluster auto-labelling ---
    # Clusters are labelled by sorting their centroid P_norm_mean:
    #   highest P_norm → HEALTHY
    #   middle P_norm  → WEAK
    #   lowest P_norm  → FAULTY
    # DBSCAN noise label (-1) is always mapped to FAULTY.
    label_healthy: str = "HEALTHY"
    label_weak:    str = "WEAK"
    label_faulty:  str = "FAULTY"
    label_noise:   str = "FAULTY"     # DBSCAN noise → faulty


@dataclass(frozen=True)
class SHAPConfig:
    # Number of background samples for the KernelExplainer.
    # More = more accurate SHAP values, slower computation.
    # 50–100 is appropriate for a fleet of 110 strings.
    background_samples: int = 50
    # Maximum number of strings to explain per call (for speed).
    max_explain: int = 30
    # Feature names shown in SHAP plots (must match IF feature order
    # in pv_unified_engine config: if_features).
    if_feature_names: Tuple[str, ...] = (
        "P_norm", "delta_P", "P_var_cv", "stat_mad", "V_str", "I_str"
    )


@dataclass(frozen=True)
class MLEvalConfig:
    # Silhouette score: 1.0 = perfect separation, -1.0 = wrong assignment.
    # A score > 0.5 is generally considered good for this use case.
    silhouette_threshold: float = 0.50
    # Minimum cluster size as fraction of fleet to be considered valid.
    min_cluster_fraction: float = 0.05


@dataclass(frozen=True)
class MLConfig:
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    shap:       SHAPConfig       = field(default_factory=SHAPConfig)
    evaluation: MLEvalConfig     = field(default_factory=MLEvalConfig)


DEFAULT_ML_CONFIG = MLConfig()
