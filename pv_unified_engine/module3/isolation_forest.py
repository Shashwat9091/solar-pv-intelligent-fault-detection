"""
Module 3 — Isolation Forest Scorer.

Batch multivariate anomaly scorer. Not a real-time alarm path —
runs on a rolling buffer of recent feature vectors and scores each
string's latest reading against a model trained on "normal" data.

Lifecycle:
  1. Accumulate: every clean cycle, add Analog feature vectors to the
     training buffer.
  2. Train: once min_train_samples is reached, fit an IsolationForest
     on the buffer. Re-fit periodically (nightly in production).
  3. Score: at each cycle, score the current feature vector for every
     string. Strings exceeding if_score_threshold → RISK_FLAG.

Why unsupervised (no labelled faults needed):
  IsolationForest learns the geometry of *normal* operating data.
  Anomalies are points that require fewer random splits to isolate —
  they are rare and different from the normal cluster. No labelled
  fault examples are required, making it applicable from day one of
  plant operation.

Practical note on the score convention:
  sklearn's decision_function returns negative values for anomalies.
  We convert to a 0–1 scale where 1 = most anomalous, using:
      score = 0.5 − 0.5 × decision_function_output
  so that the threshold in config (if_score_threshold = 0.60) has
  an intuitive "above 0.5 = leaning anomalous" interpretation.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import numpy as np

from ..config import Module3Config


class IsolationForestScorer:
    def __init__(self, config: Module3Config):
        self.cfg     = config
        self._buffer: deque = deque(maxlen=max(config.if_min_train_samples * 3, 3000))
        self._model          = None
        self._is_trained     = False
        self._features       = list(config.if_features)

    def _extract_vector(self, f: dict) -> Optional[np.ndarray]:
        """Extract a numeric feature vector from a feature dict. None if incomplete."""
        vals = []
        for feat in self._features:
            v = f.get(feat)
            if v is None:
                return None
            vals.append(float(v))
        return np.array(vals, dtype=float)

    def update_buffer(self, features: Dict[str, dict]) -> None:
        """
        Add current-cycle feature vectors to the training buffer.
        Only add "ok" quality Analog strings — polluted data corrupts the
        model's notion of normal.
        """
        for sid, f in features.items():
            if f.get("inverter_type") == "Status":
                continue
            if f.get("quality", "ok") != "ok":
                continue
            vec = self._extract_vector(f)
            if vec is not None:
                self._buffer.append(vec)

    def fit(self) -> bool:
        """
        (Re-)train the Isolation Forest on the current buffer.
        Returns True if training succeeded.
        Called nightly in production; called automatically once the
        buffer reaches min_train_samples for the first time.
        """
        if len(self._buffer) < self.cfg.if_min_train_samples:
            return False

        from sklearn.ensemble import IsolationForest as _IF
        from sklearn.preprocessing import RobustScaler

        X = np.array(self._buffer)

        # RobustScaler: median/IQR normalization, robust to the outliers
        # that are already in the buffer (a few undetected faults in the
        # training corpus won't explode the feature scales).
        self._scaler = RobustScaler()
        X_scaled     = self._scaler.fit_transform(X)

        self._model = _IF(
            n_estimators=self.cfg.if_n_estimators,
            contamination=self.cfg.if_contamination,
            random_state=42,
            n_jobs=-1,
        )
        self._model.fit(X_scaled)
        self._is_trained = True
        return True

    def score(self, features: Dict[str, dict]) -> Dict[str, Optional[float]]:
        """
        Score every Analog string this cycle.
        Returns {string_id: anomaly_score (0–1)} or None if untrained.
        Auto-triggers fit() once the buffer crosses the min threshold.
        """
        if not self._is_trained:
            if len(self._buffer) >= self.cfg.if_min_train_samples:
                self.fit()
            return {sid: None for sid in features}

        scores: Dict[str, Optional[float]] = {}
        for sid, f in features.items():
            if f.get("inverter_type") == "Status":
                scores[sid] = None
                continue

            vec = self._extract_vector(f)
            if vec is None:
                scores[sid] = None
                continue

            X_scaled  = self._scaler.transform(vec.reshape(1, -1))
            # decision_function: negative = anomaly, positive = normal
            raw_score = float(self._model.decision_function(X_scaled)[0])
            # Map to [0, 1]: 0 = normal, 1 = strongly anomalous
            normalized = max(0.0, min(1.0, 0.5 - 0.5 * raw_score))
            scores[sid] = normalized

        return scores

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    @property
    def is_trained(self) -> bool:
        return self._is_trained
