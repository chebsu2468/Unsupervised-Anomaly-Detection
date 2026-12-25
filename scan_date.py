#!/usr/bin/env python
"""scan_date.py — run anomaly detection for a specific date.

Outputs under <output_dir>/scores/:
  scores_<date>.csv  — per-row values + anomaly scores for every sensor
  meta_<date>.json   — threshold + counts
And under <output_dir>/<category>/<date>/:
  alerts_<date>.csv / .json (when alerts exist)

CLI:
    python scan_date.py 2019-01-04
    python scan_date.py 2019-01-02 2019-01-03 --force
"""
import argparse
import json
import pickle
import re
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from hvac_anomaly import SystemConfiguration, HVACAnomalyPipeline
from hvac_anomaly.detection import AnomalyDetector
from hvac_anomaly.ensemble import EnsembleManager

CACHE_VERSION = 2
MODEL_FILE = "hvac_models.pkl"
_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _log(msg: str, log=print):
    if log is not None:
        log(msg)


def _cache_path(model_dir: Path) -> Path:
    return model_dir / MODEL_FILE


def _save_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)


def _load_cache(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        if payload.get("version") != CACHE_VERSION:
            return None
        return payload
    except Exception:
        return None


def _find_first_available_date(engine) -> Optional[str]:
    base = Path(engine.base_path)
    if not base.exists():
        return None
    dates = []
    for category in engine.categories:
        cat_dir = base / category
        if not cat_dir.exists():
            continue
        for folder in cat_dir.iterdir():
            if not folder.is_dir():
                continue
            m = _DATE_RE.search(folder.name)
            if m and next(folder.glob("*.csv"), None) is not None:
                dates.append(m.group(1))
    return min(dates) if dates else None


def _fit_pipeline_models(p: HVACAnomalyPipeline, training: pd.DataFrame,
                         log=print) -> float:
    processed = p.preprocessor.preprocess(training)
    _log(f"[model] processed rows: {len(processed):,}", log)

    max_fit = 20_000
    fit_df = (processed.sample(max_fit, random_state=42)
              if len(processed) > max_fit else processed)

    p.detectors = {}
    for algo in p.config.anomaly_detection_algorithms:
        _log(f"[model] fitting {algo} on {len(fit_df):,} rows ...", log)
        det = AnomalyDetector(algo)
        try:
            det.fit(fit_df)
            p.detectors[algo] = det
            _log(f"[model] fitted {algo}", log)
        except Exception as exc:
            _log(f"[warn] failed to fit {algo}: {exc}", log)

    p.ensemble = EnsembleManager(p.detectors)

    calib_df = (processed.sample(min(max_fit, len(processed)),
                                 random_state=42)
                if len(processed) > max_fit else processed)
    individual = {}
    for name, det in p.detectors.items():
        try:
            individual[name] = det.detect(calib_df)["normalized_score"]
        except Exception as exc:
            _log(f"[warn] calibration detect failed for {name}: {exc}", log)

    if individual:
        combined = p.ensemble.combine_scores(individual)
        threshold = float(combined.quantile(0.999))
    else:
        threshold = 0.95

    p.threshold_mgr.type_thresholds["ensemble"] = threshold
    _log(f"[model] calibrated threshold = {threshold:.4f}", log)
    return threshold


def get_pipeline(source_dir: str = "CSV_Output",
                 output_dir: str = "output",
                 model_dir: str = "models",
                 train_date: Optional[str] = None,
                 force_retrain: bool = False,
                 log=print) -> HVACAnomalyPipeline:
    cache_path = _cache_path(Path(model_dir))
    config = SystemConfiguration(
        data_directory=source_dir,
        output_directory=output_dir,
        model_directory=model_dir,
    )
    p = HVACAnomalyPipeline(config)

    cache = None if force_retrain else _load_cache(cache_path)
    if cache is not None:
        _log(f"[model] loaded cache from {cache_path} "
             f"(train_date={cache.get('train_date')})", log)
        p.detectors = cache["detectors"]
        p.ensemble = cache["ensemble"]
        p.threshold_mgr = cache["threshold_mgr"]
        return p

    if train_date is None:
        train_date = _find_first_available_date(p.ingestion)
    if not train_date:
        raise RuntimeError(
            f"No training data found under {source_dir}. "
            f"Pass --train-date YYYY-MM-DD")

    _log(f"[model] no cache; training on {train_date} ...", log)
    raw_train = p.ingestion.ingest_data(train_date, train_date)
    if not raw_train:
        raise RuntimeError(f"No raw data for training date {train_date}")
    training = pd.concat(raw_train.values(), ignore_index=True)
    _log(f"[model] training rows: {len(training):,}", log)

    _fit_pipeline_models(p, training, log=log)

    _save_cache(cache_path, {
        "version": CACHE_VERSION,
        "train_date": train_date,
        "detectors": p.detectors,
        "ensemble": p.ensemble,
        "threshold_mgr": p.threshold_mgr,
    })
    _log(f"[model] saved cache → {cache_path}", log)
    return p


def _score_date(p: HVACAnomalyPipeline, date: str, log=print):
    raw = p.ingestion.ingest_data(date, date)
    threshold = p.threshold_mgr.get_threshold("ensemble")
    if not raw:
        _log(f"[scan] no raw data for {date}", log)
        return [], pd.DataFrame(), threshold, 0

    _log(f"[scan] {date}: {len(raw)} sensors, threshold={threshold:.4f}", log)

    alert_dicts: List[Dict] = []
    score_frames: List[pd.DataFrame] = []
    total = len(raw)
    first_det = next(iter(p.detectors.values()), None)

    for i, (eq_id, df) in enumerate(raw.items(), 1):
        try:
            processed = p.preprocessor.preprocess(df)
        except Exception as exc:
            _log(f"[warn] preprocess failed for {eq_id}: {exc}", log)
            continue
        if processed.empty:
            continue

        individual = {}
        for name, det in p.detectors.items():
            try:
                scored = det.detect(processed)
                individual[name] = scored["normalized_score"]
            except Exception as exc:
                _log(f"[warn] detector {name} failed for {eq_id}: {exc}", log)
        if not individual:
            continue

        try:
            combined = p.ensemble.combine_scores(individual)
        except Exception as exc:
            _log(f"[warn] ensemble failed for {eq_id}: {exc}", log)
            continue
        if len(combined) != len(processed):
            combined = combined.reindex(processed.index).fillna(0.0)

        eq_id_str = str(eq_id)
        if "::" in eq_id_str:
            device, sensor = eq_id_str.split("::", 1)
        else:
            device, sensor = eq_id_str, ""

        n = len(processed)
        rows = pd.DataFrame(index=processed.index)
        rows["timestamp"] = processed["timestamp"] if "timestamp" in processed.columns else pd.NaT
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
        if "source_file" in processed.columns:
            rows["source_file"] = processed["source_file"]
        else:
            rows["source_file"] = ""

        score_vals = combined.values.astype(float)
        rows["normalized_score"] = score_vals
        mask = score_vals >= threshold
        rows["is_alert"] = mask
        rows["anomaly_type"] = "normal"

        for idx in processed.index[mask]:
            row = processed.loc[idx]
            score = float(combined.get(idx, 0.0))
            atype = "inefficiency"
            if first_det is not None:
                try:
                    atype = first_det.get_anomaly_type(row)
                except Exception:
                    pass
            rows.at[idx, "anomaly_type"] = atype

            alert = p.alert_gen.format_alert({
                "timestamp": row.get("timestamp"),
                "equipment_id": eq_id_str,
                "system_id": row.get("system_id"),
                "category": row.get("category", "MISC"),
                "anomaly_type": atype,
                "confidence_score": score,
                "severity_level": "high" if score > 0.95 else "medium",
            })
            if not alert.get("category"):
                alert["category"] = row.get("category", "MISC")
            alert_dicts.append(alert)

        score_frames.append(rows)
        if i % 100 == 0 or i == total:
            _log(f"[scan]   {i}/{total} sensors "
                 f"(alerts: {len(alert_dicts)})", log)

    scores_df = (pd.concat(score_frames, ignore_index=True)
                 if score_frames else pd.DataFrame())
    _log(f"[scan] {date} done: {len(alert_dicts)} alerts, "
         f"{len(scores_df):,} scored rows", log)
    return alert_dicts, scores_df, threshold, total


def _write_outputs(p: HVACAnomalyPipeline, date: str,
                   alerts: List[Dict], scores_df: pd.DataFrame,
                   threshold: float, n_sensors: int,
                   output_dir: str = "output", log=print) -> Dict:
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

    files = []
    if alerts:
        groups = defaultdict(list)
        for a in alerts:
            ts = pd.to_datetime(a.get("timestamp"), errors="coerce",
                                format="mixed")
            d = ts.strftime("%Y-%m-%d") if pd.notna(ts) else date
            cat = a.get("category") or "MISC"
            groups[(d, cat)].append(a)
        for (d, cat), group in groups.items():
            files.append(p.alert_gen.generate_csv(group, d, cat))
            files.append(p.alert_gen.generate_json(group, d, cat))

    meta = {
        "date": date,
        "n_sensors": int(n_sensors),
        "n_alerts": len(alerts),
        "n_scored_rows": int(len(scores_df)),
        "threshold": float(threshold),
        "scores_file": str(scores_path),
        "alert_files": files,
    }
    with open(scores_dir / f"meta_{date}.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)

    _log(f"[scan] wrote {scores_path}", log)
    _log(f"[scan] wrote {len(files)} alert file(s)", log)

    return {
        "date": date,
        "alerts": alerts,
        "scores_df": scores_df,
        "threshold": threshold,
        "n_sensors": n_sensors,
        "files": files,
        "scores_path": str(scores_path),
        "meta_path": str(scores_dir / f"meta_{date}.json"),
    }


def run_date(date: str,
             source_dir: str = "CSV_Output",
             output_dir: str = "output",
             model_dir: str = "models",
             train_date: Optional[str] = None,
             force: bool = False,
             force_retrain: bool = False,
             log=print) -> Dict:
    out = Path(output_dir)
    scores_path = out / "scores" / f"scores_{date}.csv"
    meta_path = out / "scores" / f"meta_{date}.json"

    if not force and scores_path.exists() and meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            _log(f"[scan] {date}: cached "
                 f"({meta.get('n_alerts', 0)} alerts, "
                 f"threshold={meta.get('threshold', 0):.3f})", log)
            meta["cached"] = True
            return meta
        except Exception:
            pass

    p = get_pipeline(source_dir=source_dir,
                     output_dir=output_dir,
                     model_dir=model_dir,
                     train_date=train_date,
                     force_retrain=force_retrain,
                     log=log)
    alerts, scores_df, threshold, n_sensors = _score_date(p, date, log=log)
    result = _write_outputs(p, date, alerts, scores_df, threshold,
                            n_sensors, output_dir=output_dir, log=log)
    result["cached"] = False
    return result


def main():
    ap = argparse.ArgumentParser(
        description="Run HVAC anomaly detection for specific date(s)")
    ap.add_argument("dates", nargs="+", help="YYYY-MM-DD date(s)")
    ap.add_argument("--source-dir", default="CSV_Output")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--train-date", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--force-retrain", action="store_true")
    args = ap.parse_args()

    for date in args.dates:
        try:
            res = run_date(
                date,
                source_dir=args.source_dir,
                output_dir=args.output_dir,
                model_dir=args.model_dir,
                train_date=args.train_date,
                force=args.force,
                force_retrain=args.force_retrain,
            )
            print(f"✓ {date}: {res.get('n_alerts', 0)} alerts, "
                  f"{res.get('n_sensors', 0)} sensors, "
                  f"threshold={res.get('threshold', 0):.4f}"
                  f"{' (cached)' if res.get('cached') else ''}")
        except Exception as exc:
            print(f"✗ {date}: {exc}", file=sys.stderr)
            traceback.print_exc()


if __name__ == "__main__":
    main()
