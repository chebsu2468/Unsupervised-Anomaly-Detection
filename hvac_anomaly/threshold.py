"""Threshold Manager: known-anomaly calibration + conservative fallback."""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class ThresholdManager:

    def __init__(self, default_threshold: float = 0.95):
        self.default_threshold = default_threshold
        self.type_thresholds: Dict[str, float] = {}
        self.seasonal_adjustments: Dict[str, float] = {}
        self.calibration_history: List[Dict] = []

    def calibrate(
        self,
        scores: pd.Series,
        known_anomalies: Optional[pd.Series] = None,
        anomaly_type: str = "default",
        priority: str = "fn",
    ) -> float:
        if known_anomalies is not None and len(known_anomalies) > 0:
            min_known = float(np.min(known_anomalies))
            threshold = max(0.0, min_known - 0.05)
        else:
            threshold = self.default_threshold
        self.type_thresholds[anomaly_type] = threshold
        self.calibration_history.append({
            "anomaly_type": anomaly_type,
            "threshold": threshold,
            "priority": priority,
            "has_known": known_anomalies is not None
                          and len(known_anomalies) > 0,
        })
        return threshold

    def get_threshold(self, anomaly_type: str,
                      season: Optional[str] = None) -> float:
        base = self.type_thresholds.get(anomaly_type, self.default_threshold)
        if season:
            base = self.adjust_for_season(base, season)
        return base

    def adjust_for_season(self, base_threshold: float, season: str) -> float:
        return base_threshold * self.seasonal_adjustments.get(season, 1.0)

    def should_alert(self, score: float, anomaly_type: str) -> bool:
        return score >= self.get_threshold(anomaly_type)
