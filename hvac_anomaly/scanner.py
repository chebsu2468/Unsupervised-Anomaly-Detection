"""Score a single date using a fitted pipeline; write outputs to disk."""
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def score_date(pipeline, date: str) -> Tuple[List[Dict], pd.DataFrame, float, int]:
    """Score all sensors for one date.

    Returns (alerts, scores_df, threshold, n_sensors).
    """
    raw = pipeline.ingestion.ingest_data(date, date)
    threshold = pipeline.threshold_mgr.get_threshold("ensemble")
    if not raw:
        return [], pd.DataFrame(), threshold, 0

    alerts: List[Dict] = []
    frames: List[pd.DataFrame] = []

    for eq_id, df in raw.items():
        try:
            processed = pipeline.preprocessor.preprocess(df)
        except Exception as exc:
            logger.warning("preprocess failed for %s: %s", eq_id, exc)
            continue
        if processed.empty:
            continue

        individual = {}
        for name, det in pipeline.detectors.items():
            try:
                individual[name] = det.detect(processed)["normalized_score"]
            except Exception as exc:
                logger.warning("detector %s failed for %s: %s", name, eq_id, exc)
        if not individual:
            continue

        try:
            combined = pipeline.ensemble.combine_scores(individual)
        except Exception as exc:
            logger.warning("ensemble failed for %s: %s", eq_id, exc)
            continue
        if len(combined) != len(processed):
            combined = combined.reindex(processed.index).fillna(0.0)

        eq_id_str = str(eq_id)
        if "::" in eq_id_str:
            device, sensor = eq_id_str.split("::", 1)
        else:
            device, sensor = eq_id_str, ""

        rows = pd.DataFrame(index=processed.index)
        rows["timestamp"] = (processed["timestamp"]
                             if "timestamp" in processed.columns
                             else pd.Series(pd.NaT, index=processed.index))
        rows["equipment_id"] = (
            processed["equipment_id"] if "equipment_id" in processed.columns
            else pd.Series(eq_id_str, index=processed.index))
        rows["system_id"] = (
            processed["system_id"] if "system_id" in processed.columns
            else pd.Series("", index=processed.index))
        rows["category"] = (
            processed["category"] if "category" in processed.columns
            else pd.Series("MISC", index=processed.index))
        rows["value"] = (
            processed["value"] if "value" in processed.columns
            else pd.Series(np.nan, index=processed.index))
        rows["device"] = device
        rows["sensor"] = sensor
        rows["source_file"] = (
            processed["source_file"] if "source_file" in processed.columns
            else pd.Series("", index=processed.index))

        score_vals = combined.values.astype(float)
        rows["normalized_score"] = score_vals
        mask = score_vals >= threshold
        rows["is_alert"] = mask
        rows["anomaly_type"] = "none"

        for idx in processed.index[mask]:
            row = processed.loc[idx]
            score = float(combined.get(idx, 0.0))
            rows.at[idx, "anomaly_type"] = "anomaly"

            alert = pipeline.alert_gen.format_alert({
                "timestamp": row.get("timestamp"),
                "equipment_id": eq_id_str,
                "system_id": row.get("system_id"),
                "category": row.get("category", "MISC"),
                "anomaly_type": "anomaly",
                "confidence_score": score,
                "severity_level": "high" if score > 0.95 else "medium",
            })
            if not alert.get("category"):
                alert["category"] = row.get("category", "MISC")
            alerts.append(alert)

        frames.append(rows)

    scores_df = (pd.concat(frames, ignore_index=True)
                 if frames else pd.DataFrame())
    return alerts, scores_df, threshold, len(raw)


def write_date_outputs(
    pipeline,
    date: str,
    alerts: List[Dict],
    scores_df: pd.DataFrame,
    threshold: float,
    n_sensors: int,
    output_dir: str,
) -> Dict:
    """Write scores CSV, alert CSV/JSON, meta JSON for one date.

    Returns dict with paths and summary counts.
    """
    out = Path(output_dir)
    scores_dir = out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    scores_path = scores_dir / f"scores_{date}.csv"
    if not scores_df.empty:
        to_write = scores_df.copy()
        if "timestamp" in to_write.columns:
            to_write["timestamp"] = pd.to_datetime(
                to_write["timestamp"], errors="coerce"
            ).dt.strftime("%Y-%m-%d %H:%M:%S")
        to_write.to_csv(scores_path, index=False)
    else:
        pd.DataFrame(columns=[
            "timestamp", "equipment_id", "system_id", "category",
            "value", "device", "sensor", "source_file",
            "normalized_score", "is_alert", "anomaly_type"
        ]).to_csv(scores_path, index=False)

    files: List[str] = []
    if alerts:
        groups = defaultdict(list)
        for a in alerts:
            ts = pd.to_datetime(a.get("timestamp"), errors="coerce",
                                format="mixed")
            d = ts.strftime("%Y-%m-%d") if pd.notna(ts) else date
            cat = a.get("category") or "MISC"
            groups[(d, cat)].append(a)
        for (d, cat), group in groups.items():
            files.append(pipeline.alert_gen.generate_csv(group, d, cat))
            files.append(pipeline.alert_gen.generate_json(group, d, cat))

    meta = {
        "date": date,
        "n_sensors": int(n_sensors),
        "n_alerts": len(alerts),
        "n_scored_rows": int(len(scores_df)),
        "threshold": float(threshold),
        "scores_file": str(scores_path),
        "alert_files": files,
    }
    meta_path = scores_dir / f"meta_{date}.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)

    return {
        "date": date,
        "alerts": alerts,
        "scores_df": scores_df,
        "threshold": threshold,
        "n_sensors": n_sensors,
        "n_alerts": len(alerts),
        "files": files,
        "scores_path": str(scores_path),
        "meta_path": str(meta_path),
    }


def scan_date(pipeline, date: str, output_dir: str) -> Dict:
    """Full scan: score + write outputs. Returns result dict."""
    alerts, scores_df, threshold, n_sensors = score_date(pipeline, date)
    return write_date_outputs(pipeline, date, alerts, scores_df,
                              threshold, n_sensors, output_dir)
