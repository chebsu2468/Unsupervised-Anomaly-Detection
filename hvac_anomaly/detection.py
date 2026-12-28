"""Anomaly Detector: unsupervised algorithms, binary anomaly/none output."""
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "normalized_value", "rolling_mean", "rolling_std", "seasonal_indicator",
]


class AnomalyDetector:
    """Wrapper around sklearn anomaly detection algorithms.

    Classification is binary: a point is either "anomaly" (score >= threshold)
    or "none" (score < threshold). There is no anomaly sub-typing.
    """

    VALID_TYPES = ("anomaly", "none")

    def __init__(self, algorithm: str = "isolation_forest", **params):
        self.algorithm = algorithm
        self.params = params
        self.model = None
        self._fitted = False
        self._build_model()

    def _build_model(self):
        if self.algorithm == "isolation_forest":
            defaults = {"n_estimators": 100, "contamination": "auto",
                        "random_state": 42}
            defaults.update(self.params)
            self.model = IsolationForest(**defaults)
        elif self.algorithm == "one_class_svm":
            defaults = {"nu": 0.05, "kernel": "rbf", "gamma": "scale"}
            defaults.update(self.params)
            self.model = OneClassSVM(**defaults)
        elif self.algorithm == "lof":
            defaults = {"n_neighbors": 20, "contamination": "auto"}
            defaults.update(self.params)
            self.model = LocalOutlierFactor(novelty=True, **defaults)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

    def _extract_features(self, data: pd.DataFrame) -> np.ndarray:
        cols = [c for c in FEATURE_COLUMNS if c in data.columns]
        if not cols:
            if "value" in data.columns:
                return data[["value"]].fillna(0).values
            raise ValueError("No usable feature columns in data")
        return data[cols].fillna(0).values

    def fit(self, normal_data: pd.DataFrame) -> "AnomalyDetector":
        X = self._extract_features(normal_data)
        if len(X) == 0:
            raise ValueError("Cannot fit on empty data")
        self.model.fit(X)
        self._fitted = True
        return self

    def detect(self, test_data: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Detector must be fitted before detect()")
        X = self._extract_features(test_data)
        if hasattr(self.model, "decision_function"):
            raw = -self.model.decision_function(X)
        else:
            raw = -self.model.score_samples(X)
        result = test_data.copy()
        result["raw_score"] = raw
        result["normalized_score"] = self._normalize(raw)
        result["confidence"] = result["normalized_score"].clip(0.0, 1.0)
        result["detection_algorithm"] = self.algorithm
        return result

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        if len(scores) == 0:
            return scores
        lo, hi = float(np.min(scores)), float(np.max(scores))
        if hi - lo < 1e-12:
            return np.zeros_like(scores)
        return (scores - lo) / (hi - lo)

    def get_anomaly_type(self, row: pd.Series) -> str:
        """Binary classification — this method is only called on rows that
        already exceeded the anomaly threshold, so always returns 'anomaly'."""
        return "anomaly"

    def get_confidence_score(self, anomaly_score: float) -> float:
        return float(np.clip(anomaly_score, 0.0, 1.0))
