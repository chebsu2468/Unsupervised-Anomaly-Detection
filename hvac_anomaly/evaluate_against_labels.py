#!/usr/bin/env python
"""evaluate_against_labels.py — compute precision/recall/F1/FNR against a
labeled CSV.

Accepts BOTH label formats:
  - structured: equipment_id,timestamp,label
  - flat:       記錄時間,<sensor_column>,Anomaly(Boolean)

Usage:
    python evaluate_against_labels.py labels.csv
    python evaluate_against_labels.py labels.csv --date 2019-01-01
    python evaluate_against_labels.py labels.csv --sweep
    python evaluate_against_labels.py labels.csv --threshold 0.7
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hvac_anomaly import DataIngestionEngine
from hvac_anomaly.tuning import build_labeled_df


def find_scores_file(alerts_dir: str, date: str) -> Path:
    root = Path(alerts_dir) / "scores"
    direct = root / f"scores_{date}.csv"
    if direct.exists():
        return direct
    for p in Path(alerts_dir).rglob(f"scores_{date}.csv"):
        return p
    raise FileNotFoundError(f"scores_{date}.csv not found under {alerts_dir}")


def infer_date(labels_csv: pd.DataFrame,
               ts_col_candidates=("記錄時間", "timestamp", "time", "datetime")) -> str:
    ts_col = None
    for c in labels_csv.columns:
        if str(c).strip().lower() in [x.lower() for x in ts_col_candidates]:
            ts_col = c
            break
    if ts_col is None:
        # fall back to first datetime-parseable column
        for c in labels_csv.columns:
            if pd.to_datetime(labels_csv[c], errors="coerce",
                              format="mixed").notna().any():
                ts_col = c
                break
    if ts_col is None:
        raise ValueError("Could not detect a timestamp column in labels CSV")
    ts = pd.to_datetime(labels_csv[ts_col], errors="coerce", format="mixed")
    if ts.dropna().empty:
        raise ValueError(f"No valid timestamps in column {ts_col!r}")
    return ts.dt.strftime("%Y-%m-%d").mode().iloc[0]


def metrics_at_threshold(scores: np.ndarray, y: np.ndarray,
                         threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "threshold": threshold,
        "precision": prec, "recall": rec, "f1": f1,
        "fnr": fnr, "fpr": fpr,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def sweep_thresholds(scores: np.ndarray, y: np.ndarray,
                     lo: float = 0.2, hi: float = 0.9999,
                     n: int = 200) -> pd.DataFrame:
    rows = [metrics_at_threshold(scores, y, thr)
            for thr in np.linspace(lo, hi, n)]
    return pd.DataFrame(rows)


def print_metrics(m: dict, title: str = ""):
    if title:
        print(f"\n── {title} ──")
    print(f"  threshold:   {m['threshold']:.4f}")
    print(f"  precision:   {m['precision']:.4f}")
    print(f"  recall:      {m['recall']:.4f}")
    print(f"  F1:          {m['f1']:.4f}")
    print(f"  FNR:         {m['fnr']:.4f}   (primary success metric)")
    print(f"  FPR:         {m['fpr']:.4f}")
    print(f"  confusion:   TP={m['tp']}  FP={m['fp']}  "
          f"FN={m['fn']}  TN={m['tn']}")


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate anomaly scores against a labeled CSV")
    ap.add_argument("labels", help="Path to labels CSV")
    ap.add_argument("--alerts-dir", default="output")
    ap.add_argument("--source-dir", default="CSV_Output")
    ap.add_argument("--categories", default="AMB,EXH,MAL")
    ap.add_argument("--date", default=None,
                    help="YYYY-MM-DD of the scores file (default: infer from "
                         "labels timestamps)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Use a specific threshold (default: use threshold "
                         "from meta_<date>.json, or 0.95)")
    ap.add_argument("--sweep", action="store_true",
                    help="Sweep thresholds and show best F1 / best F-beta")
    ap.add_argument("--beta", type=float, default=2.0,
                    help="Beta for the optimal F-beta threshold (default 2.0, "
                         "recall-weighted)")
    ap.add_argument("--out-dir", default="output/eval")
    args = ap.parse_args()

    # ── Load labels ────────────────────────────────────────────────
    labels_csv = pd.read_csv(args.labels)
    if labels_csv.empty:
        print(f"Labels CSV is empty: {args.labels}", file=sys.stderr)
        sys.exit(1)
    print(f"Labels file: {args.labels} ({len(labels_csv)} rows)")
    print(f"  columns: {list(labels_csv.columns)}")

    date = args.date or infer_date(labels_csv)
    print(f"  date:    {date}")

    # ── Load scores ────────────────────────────────────────────────
    try:
        scores_file = find_scores_file(args.alerts_dir, date)
    except FileNotFoundError as exc:
        print(f"\n{exc}", file=sys.stderr)
        print(f"Run first:  python scan_date.py {date} --force",
              file=sys.stderr)
        sys.exit(1)
    scores = pd.read_csv(scores_file)
    scores["timestamp"] = pd.to_datetime(scores["timestamp"], errors="coerce",
                                          format="mixed")
    print(f"Scores file: {scores_file} ({len(scores)} rows)")

    # ── Match sensor name to equipment_id (if not already present) ─
    # build_labeled_df expects processed_df with 'sensor' column
    if "sensor" not in scores.columns:
        print("scores file has no 'sensor' column — cannot join flat labels",
              file=sys.stderr)
        sys.exit(1)

    try:
        labeled = build_labeled_df(scores, labels_csv)
    except Exception as exc:
        print(f"Could not join labels to scores: {exc}", file=sys.stderr)
        sys.exit(1)
    if labeled.empty:
        print("No rows matched between labels and scores.", file=sys.stderr)
        print("Check:", file=sys.stderr)
        print(f"  • labels date ({date}) matches the scores date",
              file=sys.stderr)
        print(f"  • sensor column name in labels matches a 'sensor' value "
              f"in scores", file=sys.stderr)
        print(f"  • sample sensor values in scores: "
              f"{scores['sensor'].dropna().unique()[:5].tolist()}",
              file=sys.stderr)
        sys.exit(1)

    n_anom = int((labeled["label"] == 1).sum())
    n_norm = int((labeled["label"] == 0).sum())
    print(f"\nMatched: {len(labeled)} rows "
          f"({n_anom} anomaly, {n_norm} normal)")
    print(f"  equipment_id: {labeled['equipment_id'].unique().tolist()}")

    if n_anom == 0 or n_norm == 0:
        print("\n[error] labels must contain both anomaly=1 and normal=0 rows",
              file=sys.stderr)
        sys.exit(1)

    # ── Pick threshold ─────────────────────────────────────────────
    threshold = args.threshold
    if threshold is None:
        meta_file = Path(scores_file).parent / f"meta_{date}.json"
        if meta_file.exists():
            import json
            with open(meta_file) as fh:
                meta = json.load(fh)
            threshold = float(meta.get("threshold", 0.95))
            print(f"Threshold (from {meta_file.name}): {threshold:.4f}")
        else:
            threshold = 0.95
            print(f"Threshold (default): {threshold:.4f}")

    scores_arr = labeled["normalized_score"].astype(float).values
    y_arr = labeled["label"].astype(int).values

    # ── Report ─────────────────────────────────────────────────────
    m_current = metrics_at_threshold(scores_arr, y_arr, threshold)
    print_metrics(m_current, title=f"At current threshold ({threshold:.4f})")

    sweep_df = None
    if args.sweep:
        sweep_df = sweep_thresholds(scores_arr, y_arr)
        best_f1 = sweep_df.loc[sweep_df["f1"].idxmax()]
        print_metrics(best_f1.to_dict(),
                      title=f"At best-F1 threshold ({best_f1['threshold']:.4f})")

        # F-beta optimal
        prec = sweep_df["precision"].values
        rec = sweep_df["recall"].values
        beta2 = args.beta ** 2
        denom = beta2 * prec + rec
        fbeta = np.where(denom > 0, (1 + beta2) * prec * rec / denom, 0.0)
        best_idx = int(np.argmax(fbeta))
        best_fb = sweep_df.iloc[best_idx].to_dict()
        best_fb["fbeta"] = float(fbeta[best_idx])
        print_metrics(best_fb,
                      title=f"At best-F{args.beta:g} threshold "
                            f"({best_fb['threshold']:.4f}, "
                            f"Fβ={best_fb['fbeta']:.4f})")

    # ── Save reports ───────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_row = labeled[[
        "timestamp", "equipment_id", "sensor", "value",
        "normalized_score", "label"
    ]].copy()
    per_row["predicted"] = (
        per_row["normalized_score"].astype(float) >= threshold
    ).astype(int)
    per_row["correct"] = per_row["label"] == per_row["predicted"]
    per_row_path = out_dir / f"eval_rows_{date}.csv"
    per_row.to_csv(per_row_path, index=False)

    if sweep_df is not None:
        sweep_path = out_dir / f"threshold_sweep_{date}.csv"
        sweep_df.to_csv(sweep_path, index=False)
        print(f"\nSaved sweep: {sweep_path}")

    # markdown report
    md_lines = [
        f"# Evaluation against labels — {date}",
        "",
        f"- **Labels file:** `{args.labels}` ({len(labels_csv)} rows)",
        f"- **Scores file:** `{scores_file}` ({len(scores)} rows)",
        f"- **Matched:** {len(labeled)} rows "
        f"({n_anom} anomaly, {n_norm} normal)",
        f"- **Equipment:** `{labeled['equipment_id'].iloc[0]}`",
        "",
        "## At current threshold "
        f"(`{threshold:.4f}`)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Precision | {m_current['precision']:.4f} |",
        f"| Recall | {m_current['recall']:.4f} |",
        f"| F1 | {m_current['f1']:.4f} |",
        f"| FNR (primary) | {m_current['fnr']:.4f} |",
        f"| FPR | {m_current['fpr']:.4f} |",
        f"| TP | {m_current['tp']} |",
        f"| FP | {m_current['fp']} |",
        f"| FN | {m_current['fn']} |",
        f"| TN | {m_current['tn']} |",
    ]
    if sweep_df is not None:
        md_lines += [
            "",
            "## Best threshold (F1)",
            "",
            f"- threshold: `{best_f1['threshold']:.4f}`",
            f"- precision: `{best_f1['precision']:.4f}`",
            f"- recall:    `{best_f1['recall']:.4f}`",
            f"- F1:        `{best_f1['f1']:.4f}`",
            f"- FNR:       `{best_f1['fnr']:.4f}`",
            "",
            f"## Best threshold (F{args.beta:g}, recall-weighted)",
            "",
            f"- threshold: `{best_fb['threshold']:.4f}`",
            f"- precision: `{best_fb['precision']:.4f}`",
            f"- recall:    `{best_fb['recall']:.4f}`",
            f"- F{args.beta:g}:        `{best_fb['fbeta']:.4f}`",
            f"- FNR:       `{best_fb['fnr']:.4f}`",
        ]
    md_path = out_dir / f"eval_report_{date}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\nWrote:")
    print(f"  {per_row_path}")
    print(f"  {md_path}")


if __name__ == "__main__":
    main()
