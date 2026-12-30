#!/usr/bin/env python
"""scan_date.py — thin CLI over hvac_anomaly.

All tuning / fitting / scoring logic lives inside the hvac_anomaly package.
This file only:
  1. Parses CLI args
  2. Loads or trains the pipeline (via the package)
  3. Calls pipeline.scan_date() (via the package)
  4. Prints the result

Usage:
    python scan_date.py 2019-01-01
    python scan_date.py 2019-01-01 2019-01-02 --force
    python scan_date.py 2019-01-01 --labels labels.csv --force-retrain
"""
import argparse
import json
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

_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _find_first_available_date(pipeline: HVACAnomalyPipeline) -> Optional[str]:
    """Find the earliest date folder containing CSVs."""
    base = Path(pipeline.ingestion.base_path)
    if not base.exists():
        return None
    dates = []
    for category in pipeline.ingestion.categories:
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


def _load_tuning_config(args) -> TuningConfig:
    """Build TuningConfig from CLI args (defaults if not provided)."""
    cfg = TuningConfig()
    if args.calibration_quantile is not None:
        cfg.calibration_quantile = args.calibration_quantile
    if args.fbeta_beta is not None:
        cfg.fbeta_beta = args.fbeta_beta
    if args.max_fit_rows is not None:
        cfg.max_fit_rows = args.max_fit_rows
    return cfg


def _load_labels(labels_path: str,
                 processed_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Read a labels CSV and join it onto processed training data.

    Supports both formats (auto-detected inside build_labeled_df):
      - flat:       記錄時間, <sensor_col>, Anomaly(Boolean)
      - structured: equipment_id, timestamp, label

    Returns the joined DataFrame (with a 'label' column) or None on failure.
    """
    if not labels_path:
        return None

    try:
        labels_csv = pd.read_csv(labels_path, encoding="utf-8-sig")
    except Exception as exc:
        print(f"[warn] failed to read labels CSV {labels_path}: {exc}",
              file=sys.stderr)
        return None

    if labels_csv.empty:
        print(f"[warn] labels CSV is empty: {labels_path}", file=sys.stderr)
        return None

    print(f"[labels] loaded {len(labels_csv)} rows from {labels_path}")
    print(f"[labels]   columns: {list(labels_csv.columns)}")

    try:
        labeled = build_labeled_df(processed_df, labels_csv)
    except Exception as exc:
        print(f"[warn] could not join labels: {exc}", file=sys.stderr)
        return None

    if labeled.empty:
        print("[warn] labels CSV produced 0 joined rows — nothing to tune on.",
              file=sys.stderr)
        print("       Check:", file=sys.stderr)
        print("         • the labels' timestamps match the training date "
              "(report shows the date detected in labels)",
              file=sys.stderr)
        print("         • the sensor column name in labels matches a "
              "'sensor' value in the CSVs", file=sys.stderr)
        return None

    n_anom = int((labeled["label"] == 1).sum())
    n_norm = int((labeled["label"] == 0).sum())
    eq_ids = labeled["equipment_id"].astype(str).unique().tolist()

    print(f"[labels] joined {len(labeled)} rows "
          f"({n_anom} anomaly, {n_norm} normal)")
    print(f"[labels]   equipment_id: "
          f"{eq_ids[:3]}{'...' if len(eq_ids) > 3 else ''}")

    if n_anom == 0:
        print("[warn] no label=1 rows → threshold tuning falls back to "
              "unsupervised quantile.", file=sys.stderr)
    if n_norm == 0:
        print("[warn] no label=0 rows → cannot compute precision; "
              "only recall is meaningful.", file=sys.stderr)
    return labeled


# ─────────────────────────────────────────────────────────────────────
# Pipeline loading / training
# ─────────────────────────────────────────────────────────────────────

def get_pipeline(
    source_dir: str = "CSV_Output",
    output_dir: str = "output",
    model_dir: str = "models",
    train_date: Optional[str] = None,
    labels_path: Optional[str] = None,
    force_retrain: bool = False,
    tuning_config: Optional[TuningConfig] = None,
    verbose: bool = True,
) -> HVACAnomalyPipeline:
    """Load cached models or train a new pipeline via the package."""
    config = SystemConfiguration(
        data_directory=source_dir,
        output_directory=output_dir,
        model_directory=model_dir,
    )
    p = HVACAnomalyPipeline(config)

    # ── Try cache first ────────────────────────────────────────────
    if not force_retrain:
        payload = p.load_models()
        if payload is not None:
            if verbose:
                print(f"[model] loaded cache from {model_dir} "
                      f"(train_date={payload.get('train_date')})")
            if labels_path:
                print("[warn] --labels was provided but models were loaded "
                      "from cache.\n"
                      "       Pass --force-retrain to re-tune using the "
                      "labels.", file=sys.stderr)
            return p

    # ── Train fresh ────────────────────────────────────────────────
    if train_date is None:
        train_date = _find_first_available_date(p)
    if not train_date:
        raise RuntimeError(f"No training data found under {source_dir}")

    if verbose:
        print(f"[model] no cache; training on {train_date} ...")

    raw = p.ingestion.ingest_data(train_date, train_date)
    if not raw:
        raise RuntimeError(f"No raw data for training date {train_date}")
    training = pd.concat(raw.values(), ignore_index=True)
    if verbose:
        print(f"[model] training rows: {len(training):,}")

    # ── Optional labeled data ──────────────────────────────────────
    labeled_df = None
    if labels_path:
        processed = p.preprocessor.preprocess(training)
        labeled_df = _load_labels(labels_path, processed)

    # ── Tune + fit + calibrate (all inside the package) ────────────
    tuning_info = p.initialize_detectors(
        training,
        tuning_config=tuning_config or TuningConfig(),
        labeled_df=labeled_df,
    )
    if verbose:
        print(f"[model] best IF params: {tuning_info.get('best_if_params')}")
        print(f"[model] threshold:      "
              f"{tuning_info.get('threshold', 0):.4f}")
        print(f"[model] fit_mode:       "
              f"{tuning_info.get('fit_mode')} "
              f"(labeled={tuning_info.get('labeled_mode')})")

    # ── Persist cache ──────────────────────────────────────────────
    p.save_models(train_date=train_date)
    if verbose:
        print(f"[model] saved cache → {Path(model_dir) / 'hvac_models.pkl'}")

    return p


# ─────────────────────────────────────────────────────────────────────
# Run a single date
# ─────────────────────────────────────────────────────────────────────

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
    verbose: bool = True,
) -> dict:
    """Run detection for one date. Returns cached meta if already done."""
    scores_path = Path(output_dir) / "scores" / f"scores_{date}.csv"
    meta_path = Path(output_dir) / "scores" / f"meta_{date}.json"

    # ── Cached result? ─────────────────────────────────────────────
    if not force and scores_path.exists() and meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            meta["cached"] = True
            if verbose:
                print(f"[scan] {date}: cached "
                      f"({meta.get('n_alerts', 0)} anomalies, "
                      f"threshold={meta.get('threshold', 0):.4f})")
            return meta
        except Exception:
            pass  # fall through to fresh scan

    # ── Fresh scan ─────────────────────────────────────────────────
    p = get_pipeline(
        source_dir=source_dir,
        output_dir=output_dir,
        model_dir=model_dir,
        train_date=train_date,
        labels_path=labels_path,
        force_retrain=force_retrain,
        tuning_config=tuning_config,
        verbose=verbose,
    )
    result = p.scan_date(date, output_dir=output_dir)
    result["cached"] = False
    return result


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Run HVAC anomaly detection for specific date(s)")
    ap.add_argument("dates", nargs="+", help="YYYY-MM-DD date(s)")

    # Paths
    ap.add_argument("--source-dir", default="CSV_Output")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--model-dir", default="models")

    # Training
    ap.add_argument("--train-date", default=None,
                    help="Date to fit on (default: earliest available)")
    ap.add_argument("--labels", default=None,
                    help="Optional labels CSV for supervised tuning. "
                         "Supports: equipment_id,timestamp,label OR "
                         "記錄時間,<sensor_col>,Anomaly(Boolean)")

    # Cache control
    ap.add_argument("--force", action="store_true",
                    help="Re-run detection even if a scores file exists")
    ap.add_argument("--force-retrain", action="store_true",
                    help="Re-fit models even if a model cache exists")

    # Tuning knobs
    ap.add_argument("--calibration-quantile", type=float, default=None,
                    help="Threshold quantile when no labels "
                         "(default: 0.999)")
    ap.add_argument("--fbeta-beta", type=float, default=None,
                    help="F-beta beta for tuning/calibration with labels "
                         "(default: 2.0, recall-weighted = FN-averse)")
    ap.add_argument("--max-fit-rows", type=int, default=None,
                    help="Subsample size for model fit (default: 20000)")

    args = ap.parse_args()
    tuning_config = _load_tuning_config(args)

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
                tuning_config=tuning_config,
            )
            print(f"✓ {date}: {res.get('n_alerts', 0)} anomalies, "
                  f"{res.get('n_sensors', 0)} sensors, "
                  f"threshold={res.get('threshold', 0):.4f}"
                  f"{' (cached)' if res.get('cached') else ''}")
        except Exception as exc:
            print(f"✗ {date}: {exc}", file=sys.stderr)
            traceback.print_exc()


if __name__ == "__main__":
    main()
