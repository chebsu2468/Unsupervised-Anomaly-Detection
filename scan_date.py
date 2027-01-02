#!/usr/bin/env python
"""scan_date.py — thin CLI over hvac_anomaly.

Supports:
  - log=        callable for GUI progress forwarding
  - model_file= named validated model in models/
  - write=      True writes to disk; False = in-memory only

CLI:
    python scan_date.py 2019-01-01                 # writes scores/alerts
    python scan_date.py 2019-01-01 --no-write      # in-memory only
    python scan_date.py 2019-01-01 --model-file validated_...pkl
"""
import argparse
import json
import pickle
import re
import sys
import traceback
from pathlib import Path
from typing import Optional

import pandas as pd

from hvac_anomaly import (
    SystemConfiguration,
    HVACAnomalyPipeline,
    TuningConfig,
    build_labeled_df,
)
from hvac_anomaly.detection import AnomalyDetector
from hvac_anomaly.ensemble import EnsembleManager

CACHE_VERSION = 3
MODEL_FILE = "hvac_models.pkl"
_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _log(msg, log=print):
    if log is not None:
        log(msg)


def _cache_path(model_dir: Path,
                filename: Optional[str] = None) -> Path:
    return model_dir / (filename or MODEL_FILE)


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


def get_pipeline(
    source_dir: str = "CSV_Output",
    output_dir: str = "output",
    model_dir: str = "models",
    train_date: Optional[str] = None,
    labels_path: Optional[str] = None,
    force_retrain: bool = False,
    tuning_config: Optional[TuningConfig] = None,
    model_file: Optional[str] = None,
    verbose: bool = True,
) -> HVACAnomalyPipeline:
    """Load pipeline — from named model file if cached, else train fresh."""
    config = SystemConfiguration(
        data_directory=source_dir,
        output_directory=output_dir,
        model_directory=model_dir,
    )
    p = HVACAnomalyPipeline(config)

    # ── Try cached model ────────────────────────────────────────────
    if not force_retrain:
        try:
            payload = p.load_models(filename=model_file)
        except TypeError:
            payload = p.load_models()
        if payload is not None:
            if verbose:
                print(f"[model] loaded "
                      f"{model_file or 'default'} from {model_dir} "
                      f"(train_date={payload.get('train_date')})",
                      flush=True)
            return p

    # ── Train fresh ─────────────────────────────────────────────────
    if train_date is None:
        train_date = _find_first_available_date(p.ingestion)
    if not train_date:
        raise RuntimeError(
            f"No training data found under {source_dir}. "
            f"Pass --train-date YYYY-MM-DD")

    if verbose:
        print(f"[model] no cache for "
              f"{model_file or 'default'}; training on {train_date} ...",
              flush=True)

    raw_train = p.ingestion.ingest_data(train_date, train_date)
    if not raw_train:
        raise RuntimeError(f"No raw data for training date {train_date}")
    training = pd.concat(raw_train.values(), ignore_index=True)
    if verbose:
        print(f"[model] training rows: {len(training):,}", flush=True)

    _fit_pipeline_models(p, training,
                         log=print if verbose else None)

    try:
        if model_file:
            p.save_models(train_date=train_date, filename=model_file)
        else:
            p.save_models(train_date=train_date)
    except TypeError:
        payload = {
            "version": CACHE_VERSION,
            "train_date": train_date,
            "detectors": p.detectors,
            "ensemble": p.ensemble,
            "threshold_mgr": p.threshold_mgr,
            "tuning_info": getattr(p, "last_tuning_info", {}),
            "preprocessor_config": {
                "interpolation_method":
                    getattr(p.preprocessor, "interpolation_method", "linear"),
                "rolling_window":
                    getattr(p.preprocessor, "rolling_window", 12),
                "normalization":
                    getattr(p.preprocessor, "normalization", "zscore"),
            },
        }
        _save_cache(_cache_path(Path(model_dir), model_file), payload)

    if verbose:
        print(f"[model] saved cache → "
              f"{_cache_path(Path(model_dir), model_file)}", flush=True)

    return p


def run_date(
    date: str,
    source_dir: str = "CSV_Output",
    output_dir: str = "output",
    model_dir: str = "models",
    train_date: Optional[str] = None,
    labels_path: Optional[str] = None,
    force: bool = False,
    force_retrain: bool = False,
    tuning_config: Optional[TuningConfig] = None,
    model_file: Optional[str] = None,
    write: bool = True,
    log=print,
    verbose: bool = True,
) -> dict:
    """Score a date.

    write=True  → compute + write scores/meta/alerts to disk (cached)
    write=False → compute only, all results returned in memory (no disk I/O)
    """
    scores_path = Path(output_dir) / "scores" / f"scores_{date}.csv"
    meta_path = Path(output_dir) / "scores" / f"meta_{date}.json"

    # Cache check only when writing — disk cache requires disk files
    if not force and write and scores_path.exists() and meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            meta["cached"] = True
            return meta
        except Exception:
            pass

    p = get_pipeline(
        source_dir=source_dir,
        output_dir=output_dir,
        model_dir=model_dir,
        train_date=train_date,
        labels_path=labels_path,
        force_retrain=force_retrain,
        tuning_config=tuning_config,
        model_file=model_file,
        verbose=verbose,
    )
    result = p.scan_date(date, output_dir=output_dir, write=write)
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
    ap.add_argument("--labels", default=None)
    ap.add_argument("--model-file", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--no-write", action="store_true",
                    help="Score in memory only — skip disk writes "
                         "(scores CSV, alerts CSV/JSON, meta JSON)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    write_enabled = not args.no_write

    for date in args.dates:
        try:
            res = run_date(
                date,
                source_dir=args.source_dir,
                output_dir=args.output_dir,
                model_dir=args.model_dir,
                train_date=args.train_date,
                labels_path=args.labels,
                force=args.force,
                force_retrain=args.force_retrain,
                model_file=args.model_file,
                write=write_enabled,
                verbose=not args.quiet,
            )
            write_note = "" if write_enabled else "  [no disk writes]"
            print(f"✓ {date}: {res.get('n_alerts', 0)} anomalies, "
                  f"{res.get('n_sensors', 0)} sensors, "
                  f"threshold={res.get('threshold', 0):.4f}"
                  f"{' (cached)' if res.get('cached') else ''}"
                  f"{write_note}")
        except Exception as exc:
            print(f"✗ {date}: {exc}", file=sys.stderr)
            traceback.print_exc()


if __name__ == "__main__":
    main()
