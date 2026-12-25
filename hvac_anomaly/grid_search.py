"""Grid Search Optimizer minimizing false negatives."""
import itertools
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .detection import AnomalyDetector

logger = logging.getLogger(__name__)


class GridSearchOptimizer:

    def __init__(self, search_spaces: Dict[str, Dict], cv_folds: int = 5):
        self.search_spaces = search_spaces
        self.cv_folds = cv_folds
        self.search_history: List[Dict] = []
        self.best_parameters: Dict = {}
        self.best_score: float = float("inf")

    # ---- expansion -----------------------------------------------------

    @staticmethod
    def _expand_space(space: Dict[str, List]) -> List[Dict]:
        keys = list(space.keys())
        return [
            dict(zip(keys, combo))
            for combo in itertools.product(*(space[k] for k in keys))
        ]

    # ---- optimization --------------------------------------------------

    def optimize(
        self,
        algorithm: str,
        train_data: pd.DataFrame,
        known_anomalies: Optional[pd.DataFrame] = None,
    ) -> Dict:
        if algorithm not in self.search_spaces:
            raise ValueError(f"No search space for {algorithm}")
        combinations = self._expand_space(self.search_spaces[algorithm])
        best_params = None
        best_score = float("inf")
        for params in combinations:
            score = self.evaluate_combination(
                algorithm, params, train_data, known_anomalies)
            self.search_history.append(
                {"algorithm": algorithm, "params": params, "score": score})
            if score < best_score:
                best_score = score
                best_params = params
        if best_params is not None:
            self.best_parameters[algorithm] = best_params
            self.best_score = best_score
        return {"best_params": best_params, "best_score": best_score}

    def evaluate_combination(
        self,
        algorithm: str,
        params: Dict,
        data: pd.DataFrame,
        known_anomalies: Optional[pd.DataFrame] = None,
    ) -> float:
        normal = self._exclude_known(data, known_anomalies)
        if len(normal) < 10:
            return float("inf")
        try:
            det = AnomalyDetector(algorithm, **params)
            det.fit(normal)
            if known_anomalies is not None and not known_anomalies.empty:
                scored = det.detect(known_anomalies)
                threshold = 0.5
                fn = (scored["normalized_score"] < threshold).sum()
                return float(fn) / len(scored)
            scored_normal = det.detect(normal)
            return float((scored_normal["normalized_score"] > 0.5).mean())
        except Exception as exc:
            logger.warning("Grid search eval failed for %s %s: %s",
                           algorithm, params, exc)
            return float("inf")

    @staticmethod
    def _exclude_known(
        data: pd.DataFrame,
        known: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        if known is None or known.empty or "timestamp" not in known.columns:
            return data
        known_ts = set(pd.to_datetime(known["timestamp"]))
        mask = ~pd.to_datetime(data["timestamp"]).isin(known_ts)
        return data[mask]

    def get_search_history(self) -> pd.DataFrame:
        return pd.DataFrame(self.search_history)
