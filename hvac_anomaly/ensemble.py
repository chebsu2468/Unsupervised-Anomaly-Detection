"""Ensemble Manager with optimized, context-adaptive weights."""
from typing import Dict, List

import numpy as np
import pandas as pd


class EnsembleManager:

    def __init__(self, detectors: Dict):
        self.detectors = detectors
        self.weights: Dict[str, float] = (
            {name: 1.0 / len(detectors) for name in detectors}
            if detectors else {}
        )
        self.weight_history: List[Dict] = []
        self.individual_performance: Dict[str, float] = {}

    def optimize_weights(
        self,
        validation_data: pd.DataFrame,
        known_anomalies: pd.DataFrame = None,
    ) -> Dict[str, float]:
        if not self.detectors:
            return {}
        perf: Dict[str, float] = {}
        for name, det in self.detectors.items():
            try:
                if known_anomalies is not None and not known_anomalies.empty:
                    scored = det.detect(known_anomalies)
                    score = float(scored["normalized_score"].mean())
                else:
                    scored = det.detect(validation_data)
                    score = float(1.0 - scored["normalized_score"].std())
                perf[name] = max(score, 1e-6)
            except Exception:
                perf[name] = 1e-6
        total = sum(perf.values())
        self.weights = {k: v / total for k, v in perf.items()}
        self.individual_performance = perf
        self.weight_history.append(dict(self.weights))
        return self.weights

    def combine_scores(
        self,
        individual_scores: Dict[str, pd.Series],
    ) -> pd.Series:
        if not individual_scores:
            return pd.Series(dtype=float)
        common = None
        for s in individual_scores.values():
            common = s.index if common is None else common.intersection(s.index)
        if common is None or len(common) == 0:
            return pd.Series(dtype=float)
        combined = None
        for name, series in individual_scores.items():
            w = self.weights.get(name, 0.0)
            aligned = series.loc[common].fillna(0.0) * w
            combined = aligned if combined is None else combined + aligned
        combined.name = "ensemble_score"
        return combined

    def get_model_contributions(self) -> Dict[str, float]:
        return dict(self.weights)

    def adapt_weights(self, anomaly_type: str,
                      equipment_category: str) -> Dict[str, float]:
        adapted = dict(self.weights)
        if anomaly_type == "silent" and "lof" in adapted:
            adapted["lof"] *= 1.5
        elif anomaly_type == "failure" and "isolation_forest" in adapted:
            adapted["isolation_forest"] *= 1.5
        total = sum(adapted.values()) or 1.0
        return {k: v / total for k, v in adapted.items()}
