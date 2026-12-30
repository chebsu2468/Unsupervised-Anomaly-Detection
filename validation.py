#!/usr/bin/env python
"""validation.py — train/tune the pipeline from labeled validation files.

Auto-discovers all CSVs in validation/ by default. Supports:
  - auto-discover:   (no --labels) → validation/*.csv, fallback to validation_set.csv
  - single file:     --labels validation_set.csv
  - directory:       --labels validation/
  - comma-separated: --labels a.csv,b.csv
  - glob pattern:    expand in shell, or pass a directory

Label file formats (both supported per file):
    記錄時間, <sensor_column>, Anomaly(Boolean)
    equipment_id, timestamp, label

Pipeline:
  1. Load all files, join each to training data via build_labeled_df
  2. Combine joined rows, dedupe by (equipment_id, timestamp)
  3. Fetch training data for all dates that appear in labels
  4. Tune + fit Isolation Forest + ensemble + threshold on labeled_df
  5. Evaluate per-file and combined (in-sample)
  6. Save reports → output/validation/
  7. Save model cache → models/hvac_models.pkl
  8. Scan all label dates → output/scores/scores_<date>.csv

Usage:
    python validation.py
    python validation.py --labels validation/
    python validation.py --labels validation/2019-01-01_R_1_冰水機_冰水機耗電量\(kW\).csv
    python validation.py --labels a.csv,b.csv --no-scan
"""
import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from hvac_anomaly import (
    SystemConfiguration,
    HVACAnomalyPipeline,
    TuningConfig,
    build_labeled_df,
    PerformanceEvaluator,
)

DEFAULT_VALIDATION_DIR = "validation"
LEGACY_LABELS_FILE = "validation_set.csv"


# ─────────────────────────────────────────────────────────────────────
# File discovery
# ─────────────────────────────────────────────────────────────────────

def _discover_validation_files(labels_arg: Optional[str]) -> List[Path]:
    """Resolve the --labels arg to a list of CSV paths."""
    if labels_arg is None:
        # Auto-discover validation/ folder
        vdir = Path(DEFAULT_VALIDATION_DIR)
        if vdir.exists() and vdir.is_dir():
            files = sorted(vdir.glob("*.csv"))
            if files:
                return files
        # Fallback: legacy validation_set.csv
        legacy = Path(LEGACY_LABELS_FILE)
        if legacy.exists():
            return [legacy]
        return []

    parts = [p.strip() for p in labels_arg.split(",") if p.strip()]
    files: List[Path] = []
    for p in parts:
        path = Path(p)
        if path.is_dir():
            files.extend(sorted(path.glob("*.csv")))
        elif path.is_file():
            files.append(path)
        else:
            print(f"[warn] labels path not found: {p}", file=sys.stderr)
    return files


# ─────────────────────────────────────────────────────────────────────
# Label loading + joining
# ─────────────────────────────────────────────────────────────────────

def _load_and_join_labels(
    processed_df: pd.DataFrame,
    files: List[Path],
) -> List[Tuple[Dict, Optional[pd.DataFrame]]]:
    """For each file: read, join via build_labeled_df, return summary + df.

    Returns list of (summary_dict, joined_df_or_None). Preserves file order,
    so per-file metrics can be reported in the same sequence.
    """
    results: List[Tuple[Dict, Optional[pd.DataFrame]]] = []

    for path in files:
        summary = {
            "file": str(path),
            "file_name": path.name,
            "n_label_rows": 0,
            "n_joined_rows": 0,
            "n_anomaly": 0,
            "n_normal": 0,
            "equipment_ids": [],
            "status": "unknown",
        }
        joined: Optional[pd.DataFrame] = None

        try:
            labels_csv = pd.read_csv(path, encoding="utf-8-sig")
        except Exception as exc:
            summary["status"] = f"read_error: {exc}"
            print(f"[warn] failed to read {path}: {exc}", file=sys.stderr)
            results.append((summary, None))
            continue

        summary["n_label_rows"] = len(labels_csv)
        if labels_csv.empty:
            summary["status"] = "empty"
            print(f"[warn] empty labels file: {path}", file=sys.stderr)
            results.append((summary, None))
            continue

        try:
            joined = build_labeled_df(processed_df, labels_csv)
        except Exception as exc:
            summary["status"] = f"join_error: {exc}"
            print(f"[warn] could not join {path.name}: {exc}", file=sys.stderr)
            results.append((summary, None))
            continue

        if joined.empty:
            summary["status"] = "no_match"
            print(f"[warn] 0 joined rows for {path.name}", file=sys.stderr)
            results.append((summary, None))
            continue

        n_anom = int((joined["label"] == 1).sum())
        n_norm = int((joined["label"] == 0).sum())
        eq_ids = joined["equipment_id"].astype(str).unique().tolist()
        summary["n_joined_rows"] = len(joined)
        summary["n_anomaly"] = n_anom
        summary["n_normal"] = n_norm
        summary["equipment_ids"] = eq_ids
        summary["status"] = "ok"

        print(f"[labels] {path.name}: joined {len(joined)} rows "
              f"({n_anom} anomaly, {n_norm} normal)")

        results.append((summary, joined))

    return results


def _combine_joined(
    results: List[Tuple[Dict, Optional[pd.DataFrame]]],
) -> pd.DataFrame:
    """Concatenate all joined frames and dedupe by (equipment_id, timestamp)."""
    ok_frames = [df for _, df in results if df is not None and not df.empty]
    if not ok_frames:
        return pd.DataFrame()

    combined = pd.concat(ok_frames, ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates(
        subset=["equipment_id", "timestamp"], keep="last"
    ).reset_index(drop=True)
    if len(combined) < before:
        print(f"[labels] deduped {before - len(combined)} overlapping rows "
              f"(kept last per (equipment_id, timestamp))")
    return combined


def _infer_dates_from_labeled(combined_df: pd.DataFrame) -> List[str]:
    if combined_df.empty or "timestamp" not in combined_df.columns:
        return []
    ts = pd.to_datetime(combined_df["timestamp"], errors="coerce",
                        format="mixed")
    dates = ts.dt.strftime("%Y-%m-%d").dropna().unique()
    return sorted(dates)


# ─────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────

def _evaluate_on_labeled(pipeline, labeled_df: pd.DataFrame) -> dict:
    """Score labeled rows with the fitted pipeline and compute metrics."""
    if labeled_df is None or labeled_df.empty:
        return {
            "threshold": 0.0,
            "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
            "false_negative_rate": 0.0, "false_positive_rate": 0.0,
            "true_positive_count": 0, "false_negative_count": 0,
            "true_negative_count": 0, "false_positive_count": 0,
            "n_labeled": 0, "n_anomaly": 0, "n_normal": 0,
            "per_row": pd.DataFrame(),
        }

    individual = {}
    for name, det in pipeline.detectors.items():
        try:
            individual[name] = det.detect(labeled_df)["normalized_score"]
        except Exception as exc:
            print(f"[warn] detector {name} failed on labeled data: {exc}",
                  file=sys.stderr)
    if not individual:
        raise RuntimeError("No detector could score labeled data")

    combined = pipeline.ensemble.combine_scores(individual)
    threshold = pipeline.threshold_mgr.get_threshold("ensemble")
    y_true = labeled_df["label"].astype(int).values
    y_score = combined.values.astype(float)
    y_pred = (y_score >= threshold).astype(int)

    ev = PerformanceEvaluator()
    m = ev.evaluate(y_pred.tolist(), y_true.tolist())

    per_row = labeled_df.copy()
    per_row["normalized_score"] = y_score
    per_row["predicted"] = y_pred
    keep_cols = ["timestamp", "equipment_id", "sensor", "value",
                 "normalized_score", "label", "predicted"]
    per_row = per_row[[c for c in keep_cols if c in per_row.columns]]

    return {
        "threshold": float(threshold),
        "precision": m.precision,
        "recall": m.recall,
        "f1_score": m.f1_score,
        "false_negative_rate": m.false_negative_rate,
        "false_positive_rate": m.false_positive_rate,
        "true_positive_count": m.true_positive_count,
        "false_negative_count": m.false_negative_count,
        "true_negative_count": m.true_negative_count,
        "false_positive_count": m.false_positive_count,
        "n_labeled": int(len(labeled_df)),
        "n_anomaly": int((y_true == 1).sum()),
        "n_normal": int((y_true == 0).sum()),
        "per_row": per_row,
    }


def _print_metrics(m: dict, title: str = "Validation metrics"):
    print(f"\n── {title} ──")
    print(f"  threshold:   {m['threshold']:.4f}")
    print(f"  precision:   {m['precision']:.4f}")
    print(f"  recall:      {m['recall']:.4f}")
    print(f"  F1:          {m['f1_score']:.4f}")
    print(f"  FNR:         {m['false_negative_rate']:.4f}   "
          f"(primary success metric)")
    print(f"  FPR:         {m['false_positive_rate']:.4f}")
    print(f"  confusion:   TP={m['true_positive_count']}  "
          f"FP={m['false_positive_count']}  "
          f"FN={m['false_negative_count']}  "
          f"TN={m['true_negative_count']}")
    print(f"  labeled rows: {m['n_labeled']} "
          f"({m['n_anomaly']} anomaly, {m['n_normal']} normal)")


def _print_per_file_table(per_file_metrics: List[dict]):
    ok = [m for m in per_file_metrics if m.get("status") == "ok"]
    failed = [m for m in per_file_metrics if m.get("status") != "ok"]

    if ok:
        print(f"\n── Per-file metrics ──")
        print(f"  {'file':<52} {'rows':>6} {'anom':>5} "
              f"{'prec':>6} {'rec':>6} {'F1':>6} {'FNR':>6}")
        for m in ok:
            fname = Path(m["file"]).name[:50]
            print(f"  {fname:<52} {m['n_labeled']:>6} {m['n_anomaly']:>5} "
                  f"{m['precision']:>6.3f} {m['recall']:>6.3f} "
                  f"{m['f1_score']:>6.3f} {m['false_negative_rate']:>6.3f}")

    if failed:
        print(f"\n── Skipped files ──")
        for m in failed:
            print(f"  {Path(m['file']).name}: {m.get('status', 'unknown')}")


# ─────────────────────────────────────────────────────────────────────
# Reports
# ─────────────────────────────────────────────────────────────────────

def _save_reports(metrics: dict, per_file_metrics: List[dict],
                  date_range_str: str, out_dir: str) -> dict:
    out = Path(out_dir) / "validation"
    out.mkdir(parents=True, exist_ok=True)

    per_row_path = out / f"validation_rows_{date_range_str}.csv"
    metrics["per_row"].to_csv(per_row_path, index=False)

    combined_json = {k: v for k, v in metrics.items() if k != "per_row"}
    metrics_path = out / f"validation_metrics_{date_range_str}.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump({
            "combined": combined_json,
            "per_file": per_file_metrics,
        }, fh, indent=2, default=str)

    md_lines = [
        f"# Validation Report — {date_range_str}",
        "",
        "## Combined metrics (all labeled rows)",
        "",
        f"- **Threshold:** `{metrics['threshold']:.4f}`",
        f"- **Labeled rows:** {metrics['n_labeled']} "
        f"({metrics['n_anomaly']} anomaly, {metrics['n_normal']} normal)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Precision | {metrics['precision']:.4f} |",
        f"| Recall | {metrics['recall']:.4f} |",
        f"| F1 | {metrics['f1_score']:.4f} |",
        f"| FNR (primary) | {metrics['false_negative_rate']:.4f} |",
        f"| FPR | {metrics['false_positive_rate']:.4f} |",
        f"| TP | {metrics['true_positive_count']} |",
        f"| FP | {metrics['false_positive_count']} |",
        f"| FN | {metrics['false_negative_count']} |",
        f"| TN | {metrics['true_negative_count']} |",
        "",
    ]

    ok_files = [m for m in per_file_metrics if m.get("status") == "ok"]
    failed_files = [m for m in per_file_metrics if m.get("status") != "ok"]

    if ok_files:
        md_lines += [
            "## Per-file metrics",
            "",
            "| File | Rows | Anom | Prec | Rec | F1 | FNR | FPR |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m in ok_files:
            fname = Path(m["file"]).name
            md_lines.append(
                f"| {fname} | {m['n_labeled']} | {m['n_anomaly']} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1_score']:.3f} | {m['false_negative_rate']:.3f} | "
                f"{m['false_positive_rate']:.3f} |")
        md_lines.append("")

    if failed_files:
        md_lines += ["## Skipped files", ""]
        for m in failed_files:
            md_lines.append(f"- `{Path(m['file']).name}`: "
                            f"{m.get('status', 'unknown')}")
        md_lines.append("")

    md_lines += [
        "## Notes",
        "",
        "- Metrics are **in-sample**: the threshold was chosen by F-beta sweep "
        "on this exact labeled set, so they are optimistic.",
        "- For an honest out-of-sample evaluation, hold out a second day's "
        "labels and use `evaluate_against_labels.py`.",
    ]

    md_path = out / f"validation_report_{date_range_str}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "per_row": str(per_row_path),
        "metrics_json": str(metrics_path),
        "report_md": str(md_path),
    }


# ─────────────────────────────────────────────────────────────────────
# Main entry
# ─────────────────────────────────────────────────────────────────────

def run_validation(
    labels_arg: Optional[str] = None,
    date: Optional[str] = None,
    source_dir: str = "CSV_Output",
    output_dir: str = "output",
    model_dir: str = "models",
    calibration_quantile: Optional[float] = None,
    fbeta_beta: Optional[float] = None,
    max_fit_rows: Optional[int] = None,
    scan_after: bool = True,
    save_models: bool = True,
) -> dict:
    """Train/tune from labeled data, evaluate, save, optionally scan."""
    # ── 1. Discover labels files ──────────────────────────────────
    files = _discover_validation_files(labels_arg)
    if not files:
        raise FileNotFoundError(
            f"No labels files found.\n"
            f"  Auto-discover tried: {DEFAULT_VALIDATION_DIR}/*.csv, "
            f"{LEGACY_LABELS_FILE}\n"
            f"  Provide --labels PATH, or create validation/ with labeled CSVs.")

    print(f"[labels] {len(files)} file(s) discovered:")
    for f in files:
        print(f"[labels]   {f}")

    # ── 2. Fetch training data ────────────────────────────────────
    # We need processed data to join labels against. But the date(s) come
    # from the labels themselves — chicken and egg. Two-pass:
    #   a) Peek at label timestamps to get date range
    #   b) Fetch training data for that range, preprocess, then join

    # Peek at timestamps from each file (no join yet)
    peek_dates = []
    for f in files:
        try:
            df = pd.read_csv(f, encoding="utf-8-sig", nrows=5000)
            # Find timestamp column
            ts_col = None
            for c in df.columns:
                cl = str(c).strip().lower()
                if cl in ("timestamp", "time", "datetime", "date_time",
                          "記錄時間", "時間", "時間戳"):
                    ts_col = c
                    break
            if ts_col is None:
                continue
            ts = pd.to_datetime(df[ts_col], errors="coerce", format="mixed")
            peek_dates.extend(ts.dt.strftime("%Y-%m-%d").dropna().unique())
        except Exception:
            continue

    if date:
        train_start = train_end = date
    elif peek_dates:
        train_start = min(peek_dates)
        train_end = max(peek_dates)
    else:
        raise RuntimeError(
            "Could not infer dates from labels. Pass --date YYYY-MM-DD.")

    print(f"[data] fetching training data {train_start} → {train_end} ...")
    cfg = SystemConfiguration(
        data_directory=source_dir,
        output_directory=output_dir,
        model_directory=model_dir,
    )
    p = HVACAnomalyPipeline(cfg)

    raw = p.ingestion.ingest_data(train_start, train_end)
    if not raw:
        raise RuntimeError(
            f"No raw data found for {train_start}..{train_end} under "
            f"{source_dir}. Check the date and folder structure.")
    training = pd.concat(raw.values(), ignore_index=True)
    print(f"[data] {len(raw)} sensors, {len(training):,} rows")

    # ── 3. Preprocess + join labels ───────────────────────────────
    processed = p.preprocessor.preprocess(training)
    results = _load_and_join_labels(processed, files)

    combined_labeled = _combine_joined(results)
    if combined_labeled.empty:
        raise RuntimeError(
            "Labels produced 0 joined rows across all files.\n"
            "Check:\n"
            "  • timestamps in labels match the CSVs\n"
            "  • sensor column in labels matches a sensor in the CSVs\n"
            "  • files haven't been moved or renamed")

    n_anom = int((combined_labeled["label"] == 1).sum())
    n_norm = int((combined_labeled["label"] == 0).sum())
    print(f"[labels] combined: {len(combined_labeled)} rows "
          f"({n_anom} anomaly, {n_norm} normal)")

    if n_anom == 0:
        raise RuntimeError("Labels contain 0 anomaly rows — need label=1.")
    if n_norm == 0:
        raise RuntimeError("Labels contain 0 normal rows — need label=0.")

    # ── 4. Determine date range for reports and scan ──────────────
    dates = _infer_dates_from_labeled(combined_labeled)
    if not dates:
        dates = [train_start]
    date_range_str = (dates[0] if len(dates) == 1
                      else f"{dates[0]}_to_{dates[-1]}")
    print(f"[labels] dates: {dates}")

    # ── 5. Tune + fit + calibrate ─────────────────────────────────
    tuning = TuningConfig()
    if calibration_quantile is not None:
        tuning.calibration_quantile = calibration_quantile
    if fbeta_beta is not None:
        tuning.fbeta_beta = fbeta_beta
    if max_fit_rows is not None:
        tuning.max_fit_rows = max_fit_rows

    print(f"[model] tuning + fitting ...")
    info = p.initialize_detectors(
        training,
        tuning_config=tuning,
        labeled_df=combined_labeled,
    )
    print(f"[model] best IF params: {info.get('best_if_params')}")
    print(f"[model] threshold:      {info.get('threshold', 0):.4f}")
    print(f"[model] fit_mode:       {info.get('fit_mode')}")

    # ── 6. Evaluate per-file then combined ────────────────────────
    per_file_metrics: List[dict] = []
    for summary, joined_df in results:
        if summary["status"] != "ok" or joined_df is None or joined_df.empty:
            per_file_metrics.append({
                **summary,
                "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
                "false_negative_rate": 0.0, "false_positive_rate": 0.0,
                "n_labeled": 0, "n_anomaly": 0, "n_normal": 0,
            })
            continue
        try:
            m = _evaluate_on_labeled(p, joined_df)
            per_file_metrics.append({
                "file": summary["file"],
                "file_name": summary["file_name"],
                "status": "ok",
                "n_labeled": m["n_labeled"],
                "n_anomaly": m["n_anomaly"],
                "n_normal": m["n_normal"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "false_negative_rate": m["false_negative_rate"],
                "false_positive_rate": m["false_positive_rate"],
            })
        except Exception as exc:
            per_file_metrics.append({
                **summary,
                "status": f"eval_error: {exc}",
                "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
                "false_negative_rate": 0.0, "false_positive_rate": 0.0,
                "n_labeled": 0, "n_anomaly": 0, "n_normal": 0,
            })

    combined_metrics = _evaluate_on_labeled(p, combined_labeled)
    _print_metrics(combined_metrics,
                   title=f"Combined validation metrics — {date_range_str}")
    _print_per_file_table(per_file_metrics)

    # ── 7. Save reports ───────────────────────────────────────────
    report_files = _save_reports(combined_metrics, per_file_metrics,
                                  date_range_str, output_dir)

    # ── 8. Save model cache ───────────────────────────────────────
    model_path = None
    if save_models:
        model_path = p.save_models(train_date=date_range_str)
        print(f"[model] saved cache → {model_path}")

    # ── 9. Scan all label dates ───────────────────────────────────
    scan_results = []
    if scan_after:
        for d in dates:
            print(f"[scan] scanning {d} with tuned model ...")
            try:
                r = p.scan_date(d, output_dir=output_dir)
                scan_results.append({
                    "date": d,
                    "n_alerts": r["n_alerts"],
                    "n_sensors": r["n_sensors"],
                    "threshold": r["threshold"],
                })
                print(f"[scan] {d}: {r['n_alerts']} anomalies, "
                      f"{r['n_sensors']} sensors, "
                      f"threshold={r['threshold']:.4f}")
            except Exception as exc:
                print(f"[warn] scan failed for {d}: {exc}", file=sys.stderr)

    return {
        "date_range": date_range_str,
        "dates": dates,
        "n_files": len(files),
        "training_rows": len(training),
        "labeled_rows": len(combined_labeled),
        "n_anomaly_labels": n_anom,
        "n_normal_labels": n_norm,
        "tuning_info": info,
        "metrics": {k: v for k, v in combined_metrics.items()
                    if k != "per_row"},
        "per_file_metrics": per_file_metrics,
        "report_files": report_files,
        "model_path": model_path,
        "scan_results": scan_results,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Train/tune the pipeline from labeled validation files")
    ap.add_argument("--labels", default=None,
                    help="Labels source: single file, directory, comma-list, "
                         "or omit to auto-discover validation/*.csv")
    ap.add_argument("--date", default=None,
                    help="Override date for training data fetch "
                         "(default: inferred from labels)")
    ap.add_argument("--source-dir", default="CSV_Output")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--calibration-quantile", type=float, default=None,
                    help="Threshold quantile fallback if no labels "
                         "(default 0.999)")
    ap.add_argument("--fbeta-beta", type=float, default=None,
                    help="F-beta beta for threshold tuning (default 2.0, "
                         "recall-weighted = FN-averse)")
    ap.add_argument("--max-fit-rows", type=int, default=None,
                    help="Subsample size for model fit (default 20000)")
    ap.add_argument("--no-scan", action="store_true",
                    help="Do not scan dates after training")
    ap.add_argument("--no-save", action="store_true",
                    help="Do not persist the trained model cache")
    args = ap.parse_args()

    try:
        result = run_validation(
            labels_arg=args.labels,
            date=args.date,
            source_dir=args.source_dir,
            output_dir=args.output_dir,
            model_dir=args.model_dir,
            calibration_quantile=args.calibration_quantile,
            fbeta_beta=args.fbeta_beta,
            max_fit_rows=args.max_fit_rows,
            scan_after=not args.no_scan,
            save_models=not args.no_save,
        )
        print(f"\n✓ validation complete for {result['date_range']}")
        print(f"  files:     {result['n_files']}")
        print(f"  labeled:   {result['labeled_rows']} rows "
              f"({result['n_anomaly_labels']} anomaly, "
              f"{result['n_normal_labels']} normal)")
        print(f"  FNR:       {result['metrics']['false_negative_rate']:.4f}")
        print(f"  F1:        {result['metrics']['f1_score']:.4f}")
        print(f"  report:    {result['report_files']['report_md']}")
    except Exception as exc:
        print(f"✗ validation failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
