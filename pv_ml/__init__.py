"""
pv_ml — Phase 9: Machine Learning & Explainable AI Module
==========================================================
Adds clustering, SHAP explanations and ML evaluation to the pipeline.

  K-Means + DBSCAN : automatically group strings into HEALTHY / WEAK / FAULTY
  SHAP             : explain why the IF model or NPDFD declared a fault
  MLEvaluationReport : silhouette, Precision/Recall/F1, Cohen's κ, feature importance
"""
from .ml_module import MLModule, MLResult
from .feature_matrix import FeatureMatrixBuilder
from .clustering.kmeans_clusterer import KMeansClusterer
from .clustering.dbscan_clusterer import DBSCANClusterer
from .explainability.shap_explainer import SHAPExplainer, SHAPExplanation
from .evaluation.ml_report import MLEvaluationReport
from .config import MLConfig, DEFAULT_ML_CONFIG

__all__ = [
    "MLModule", "MLResult", "FeatureMatrixBuilder",
    "KMeansClusterer", "DBSCANClusterer",
    "SHAPExplainer", "SHAPExplanation",
    "MLEvaluationReport", "MLConfig", "DEFAULT_ML_CONFIG",
]
