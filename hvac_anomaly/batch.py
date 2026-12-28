"""Batch Processor: historical chunked processing."""
import logging
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


class BatchProcessor:

    def __init__(
        self,
        ingestion,
        preprocessor,
        detectors: Dict,
        ensemble,
        threshold_mgr,
        alert_gen,
        batch_size: int = 10000,
    ):
        self.ingestion = ingestion
        self.preprocessor = preprocessor
        self.detectors = detectors
        self.ensemble = ensemble
        self.threshold_mgr = threshold_mgr
        self.alert_gen = alert_gen
        self.batch_size = batch_size

    def process_range(self, start_date: str, end_date: str):
        """Returns (alerts, scores_df)."""
        alerts: List[Dict] = []
        all_scores: List[pd.DataFrame] = []
        raw = self.ingestion.ingest_data(start_date, end_date)
        for eq_id, df in raw.items():
            for start in range(0, len(df), self.batch_size):
                batch = df.iloc[start:start + self.batch_size]
                try:
                    a, s = self._process_batch(eq_id, batch)
                    alerts.extend(a)
                    if s is not None and not s.empty:
                        all_scores.append(s)
                except Exception as exc:
                    logger.error("Batch failed for %s: %s", eq_id, exc)
        scores_df = (pd.concat(all_scores, ignore_index=True)
                     if all_scores else pd.DataFrame())
        return alerts, scores_df

    def _process_batch(self, eq_id: str, batch: pd.DataFrame):
        processed = self.preprocessor.preprocess(batch)
        individual: Dict[str, pd.Series] = {}
        for name, det in self.detectors.items():
            try:
                scored = det.detect(processed)
                individual[name] = scored["normalized_score"]
            except Exception as exc:
                logger.warning("Detector %s failed on %s: %s", name, eq_id, exc)
        if not individual:
            return [], pd.DataFrame()

        combined = self.ensemble.combine_scores(individual)
        threshold = self.threshold_mgr.get_threshold("ensemble")

        rows = processed[["timestamp", "equipment_id", "system_id",
                          "category", "value"]].copy()
        rows["normalized_score"] = combined.values
        rows["is_alert"] = combined.values >= threshold
        rows["anomaly_type"] = "none"

        alerts: List[Dict] = []
        for idx, score in combined.items():
            if score < threshold:
                continue
            row = processed.loc[idx]
            atype = "anomaly"
            rows.loc[idx, "anomaly_type"] = atype
            alerts.append(self.alert_gen.format_alert({
                "timestamp": row.get("timestamp"),
                "equipment_id": eq_id,
                "system_id": row.get("system_id"),
                "category": row.get("category", "MISC"),
                "anomaly_type": atype,
                "confidence_score": float(score),
                "severity_level": "high" if score > 0.95 else "medium",
            }))
        return alerts, rows
