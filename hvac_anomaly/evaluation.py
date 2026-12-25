"""Performance Evaluator: metrics, confusion matrix, recommendations."""
from typing import List

import numpy as np
import pandas as pd

from .models import PerformanceMetrics


class PerformanceEvaluator:

    def evaluate(
        self,
        predictions: List[bool],
        actual: List[bool],
    ) -> PerformanceMetrics:
        pred = np.asarray(predictions, dtype=bool)
        act = np.asarray(actual, dtype=bool)
        tp = int(np.sum(pred & act))
        fp = int(np.sum(pred & ~act))
        fn = int(np.sum(~pred & act))
        tn = int(np.sum(~pred & ~act))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return PerformanceMetrics(
            precision=precision, recall=recall, f1_score=f1,
            false_negative_rate=fnr, false_positive_rate=fpr,
            true_positive_count=tp, false_negative_count=fn,
            true_negative_count=tn, false_positive_count=fp,
        )

    def calculate_false_negative_rate(
        self,
        predictions: List[bool],
        actual: List[bool],
    ) -> float:
        return self.evaluate(predictions, actual).false_negative_rate

    def generate_confusion_matrix(
        self,
        predictions: List[bool],
        actual: List[bool],
    ) -> pd.DataFrame:
        pred = np.asarray(predictions, dtype=bool)
        act = np.asarray(actual, dtype=bool)
        return pd.DataFrame(
            [
                [int(np.sum(~pred & ~act)), int(np.sum(~pred & act))],
                [int(np.sum(pred & ~act)), int(np.sum(pred & act))],
            ],
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"],
        )

    def get_improvement_recommendations(
        self,
        metrics: PerformanceMetrics,
    ) -> List[str]:
        recs: List[str] = []
        if metrics.false_negative_rate > 0.05:
            recs.append("FNR above target; lower thresholds conservatively.")
        if metrics.false_positive_rate > 0.15:
            recs.append("FPR high; refine ensemble weights.")
        if metrics.recall < 0.95:
            recs.append("Recall below target; add training data.")
        if not recs:
            recs.append("Metrics within targets; continue monitoring.")
        return recs
