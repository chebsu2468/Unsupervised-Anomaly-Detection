"""Hierarchical Analyzer: system ↔ equipment level detection and correlation."""
import numpy as np
import pandas as pd

from .detection import AnomalyDetector


class HierarchicalAnalyzer:

    def __init__(self, hierarchy_map: dict):
        self.hierarchy_map = hierarchy_map
        self.equipment_to_system = {
            eq: sys_id
            for sys_id, eqs in hierarchy_map.items()
            for eq in eqs
        }

    # ---- equipment level ----------------------------------------------

    def analyze_equipment_level(
        self,
        equipment_data: dict,
        detectors: dict,
    ) -> pd.DataFrame:
        rows = []
        for eq_id, df in equipment_data.items():
            if df is None or df.empty:
                continue
            score_cols = []
            for det in detectors.values():
                try:
                    scored = det.detect(df)
                    score_cols.append(scored["normalized_score"].values)
                except Exception:
                    continue
            if not score_cols:
                continue
            avg = np.mean(score_cols, axis=0)
            out = df[["timestamp", "equipment_id"]].copy()
            out["anomaly_score"] = avg
            out["hierarchical_level"] = "equipment"
            rows.append(out)
        if not rows:
            return pd.DataFrame(
                columns=["timestamp", "equipment_id", "anomaly_score",
                         "hierarchical_level"])
        return pd.concat(rows, ignore_index=True)

    # ---- system level --------------------------------------------------

    def analyze_system_level(
        self,
        equipment_data: dict,
        detectors: dict,
    ) -> pd.DataFrame:
        eq_scores = self.analyze_equipment_level(equipment_data, detectors)
        if eq_scores.empty:
            return eq_scores
        eq_scores["system_id"] = eq_scores["equipment_id"].map(
            self.equipment_to_system)
        agg = (
            eq_scores.groupby(["timestamp", "system_id"])
                     .agg(anomaly_score=("anomaly_score", "max"))
                     .reset_index()
        )
        agg["hierarchical_level"] = "system"
        return agg

    # ---- correlation ---------------------------------------------------

    def correlate_anomalies(
        self,
        system_scores: pd.DataFrame,
        equipment_scores: pd.DataFrame,
    ) -> dict:
        if system_scores.empty or equipment_scores.empty:
            return {}
        out = {}
        for sys_id, s_group in system_scores.groupby("system_id"):
            for eq in self.hierarchy_map.get(sys_id, []):
                e_group = equipment_scores[
                    equipment_scores["equipment_id"] == eq]
                if e_group.empty:
                    continue
                merged = pd.merge(
                    s_group[["timestamp", "anomaly_score"]],
                    e_group[["timestamp", "anomaly_score"]],
                    on="timestamp", suffixes=("_sys", "_eq"),
                )
                if len(merged) > 1:
                    corr = merged["anomaly_score_sys"].corr(
                        merged["anomaly_score_eq"])
                    out[f"{sys_id}->{eq}"] = (
                        float(corr) if not np.isnan(corr) else 0.0)
        return out

    # ---- context -------------------------------------------------------

    def get_hierarchical_context(self, equipment_id: str) -> dict:
        sys_id = self.equipment_to_system.get(equipment_id)
        if sys_id is None:
            return {}
        return {
            "system_id": sys_id,
            "equipment_id": equipment_id,
            "siblings": [
                e for e in self.hierarchy_map.get(sys_id, [])
                if e != equipment_id
            ],
        }
