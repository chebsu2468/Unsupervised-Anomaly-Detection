#!/usr/bin/env python
"""problem_report.py — aggregate alerts to a 'device + date' problem report.

Reads output/**/alerts_*.csv (from scan_date.py / HVACAnomalyPipeline.run())
and produces:
  - output/report/problem_report.csv   (full detail)
  - output/report/problem_report_by_device.csv
  - output/report/problem_report.md    (human-readable)
  - console summary

Classification is binary: every alert is an "anomaly".

Usage:
    python problem_report.py
    python problem_report.py --min-score 0.95
    python problem_report.py --start-date 2019-01-01 --end-date 2019-01-31
    python problem_report.py --device "R_1_冰水機"
"""
import argparse
from pathlib import Path

import pandas as pd


def parse_equipment_id(eq_id):
    """`R_1_冰水機::冰水機耗電量(kW)` → ('R_1_冰水機', '冰水機耗電量(kW)')"""
    s = str(eq_id)
    if "::" in s:
        return s.split("::", 1)
    return s, ""


def collect_alert_files(alerts_dir, start_date=None, end_date=None):
    root = Path(alerts_dir)
    if not root.exists():
        return []
    files = sorted(root.rglob("alerts_*.csv"))
    if start_date or end_date:
        out = []
        for f in files:
            try:
                date = f.stem.split("_", 1)[1]
            except Exception:
                continue
            if start_date and date < start_date:
                continue
            if end_date and date > end_date:
                continue
            out.append(f)
        files = out
    return files


def load_alerts(files):
    frames = []
    for p in files:
        try:
            df = pd.read_csv(p)
            if not df.empty:
                frames.append(df)
        except Exception as exc:
            print(f"warn: could not read {p}: {exc}")
    if not frames:
        return pd.DataFrame()
    alerts = pd.concat(frames, ignore_index=True)
    parts = alerts["equipment_id"].apply(parse_equipment_id)
    alerts["device"] = parts.apply(lambda t: t[0])
    alerts["sensor"] = parts.apply(lambda t: t[1])
    alerts["timestamp"] = pd.to_datetime(
        alerts["timestamp"], errors="coerce", format="mixed")
    alerts["date"] = alerts["timestamp"].dt.strftime("%Y-%m-%d")
    alerts["confidence_score"] = alerts["confidence_score"].astype(float)
    # Binary normalization — every alert is an "anomaly".
    # Old alert CSVs may contain "failure" / "inefficiency" / "temporal" / "silent".
    if "anomaly_type" in alerts.columns:
        alerts["anomaly_type"] = "anomaly"
    return alerts


def classify_level(max_score, n_alerts):
    if max_score >= 0.95 or n_alerts >= 10:
        return "HIGH"
    if max_score >= 0.85 or n_alerts >= 3:
        return "MEDIUM"
    return "LOW"


def aggregate_by_device_date(alerts):
    rows = []
    for (date, device), grp in alerts.groupby(["date", "device"]):
        max_score = float(grp["confidence_score"].max())
        n_alerts = int(len(grp))
        types = grp["anomaly_type"].fillna("anomaly").value_counts()
        types_txt = ", ".join(f"{k}×{v}" for k, v in types.items())
        sensors = grp["sensor"].dropna().value_counts()
        sensors_txt = ", ".join(f"{s}({n})" for s, n in sensors.items())
        ts_min = grp["timestamp"].min()
        ts_max = grp["timestamp"].max()
        rows.append({
            "date": date,
            "device": device,
            "system_id": grp["system_id"].iloc[0]
                         if "system_id" in grp.columns else "",
            "category": grp["category"].iloc[0]
                        if "category" in grp.columns else "",
            "problem_level": classify_level(max_score, n_alerts),
            "n_alerts": n_alerts,
            "n_sensors": int(grp["sensor"].nunique()),
            "max_score": round(max_score, 3),
            "mean_score": round(float(grp["confidence_score"].mean()), 3),
            "first_seen": (ts_min.strftime("%H:%M") if pd.notna(ts_min) else ""),
            "last_seen": (ts_max.strftime("%H:%M") if pd.notna(ts_max) else ""),
            "anomaly_types": types_txt,
            "top_sensors": sensors_txt[:200],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    level_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    df["_lvl"] = df["problem_level"].map(level_order)
    df = df.sort_values(["date", "_lvl", "max_score"],
                        ascending=[True, True, False]).drop(columns="_lvl")
    return df.reset_index(drop=True)


def aggregate_by_device_all_dates(alerts):
    rows = []
    for device, grp in alerts.groupby("device"):
        rows.append({
            "device": device,
            "system_id": grp["system_id"].iloc[0]
                         if "system_id" in grp.columns else "",
            "category": grp["category"].iloc[0]
                        if "category" in grp.columns else "",
            "n_days": int(grp["date"].nunique()),
            "n_alerts": int(len(grp)),
            "max_score": round(float(grp["confidence_score"].max()), 3),
            "dates": ", ".join(sorted(grp["date"].dropna().unique())),
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["n_alerts", "max_score"],
                          ascending=[False, False]).reset_index(drop=True)


def write_markdown(by_dd, by_dev, path, min_score, start_date, end_date):
    lines = ["# HVAC Anomaly — Problem Report", ""]
    if start_date or end_date:
        lines.append(f"**Date range:** {start_date or '*'} → {end_date or '*'}")
    lines.append(f"**Min score filter:** {min_score}")
    if not by_dd.empty:
        lines.append(f"**Dates with problems:** {by_dd['date'].nunique()}")
        lines.append(f"**Devices with problems:** {by_dd['device'].nunique()}")
        lines.append(f"**Total anomalies:** {int(by_dd['n_alerts'].sum()):,}")
    lines.append("")

    if by_dd.empty:
        lines.append("No anomalies found.")
        Path(path).write_text("\n".join(lines), encoding="utf-8")
        return

    lines.append("## Per device × date")
    lines.append("")
    lines.append("| Date | Device | System | Level | Anomalies | Max | Window | Sensors |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in by_dd.iterrows():
        lines.append(
            f"| {r['date']} | {r['device']} | {r['system_id']} | "
            f"{r['problem_level']} | {r['n_alerts']} | {r['max_score']} | "
            f"{r['first_seen']}–{r['last_seen']} | "
            f"{r['top_sensors'][:80]} |")
    lines.append("")

    lines.append("## Device ranking (all dates combined)")
    lines.append("")
    lines.append("| Device | System | Days | Anomalies | Max | Dates |")
    lines.append("|---|---|---|---|---|---|")
    for _, r in by_dev.head(30).iterrows():
        lines.append(
            f"| {r['device']} | {r['system_id']} | {r['n_days']} | "
            f"{r['n_alerts']} | {r['max_score']} | {r['dates'][:80]} |")
    lines.append("")

    Path(path).write_text("\n".join(lines), encoding="utf-8")


def print_console(by_dd, by_dev, alerts):
    print(f"\n{'='*70}")
    print(f"PROBLEM REPORT")
    print(f"{'='*70}")
    print(f"  total anomalies:   {len(alerts):,}")
    print(f"  dates affected:    {alerts['date'].nunique()}")
    print(f"  devices affected:  {alerts['device'].nunique()}")
    print(f"  sensors affected:  {alerts['sensor'].nunique()}")

    print(f"\n── TOP PROBLEM DEVICES (any date) ──")
    if by_dev.empty:
        print("  (none)")
    else:
        print(f"  {'device':<30} {'system':<32} {'days':>4} "
              f"{'anom':>7} {'max':>6}")
        for _, r in by_dev.head(20).iterrows():
            print(f"  {str(r['device'])[:30]:<30} "
                  f"{str(r['system_id'])[:32]:<32} "
                  f"{r['n_days']:>4} {r['n_alerts']:>7} "
                  f"{r['max_score']:>6.3f}")

    print(f"\n── HIGH-SEVERITY (device × date) — top 30 ──")
    high = by_dd[by_dd["problem_level"] == "HIGH"]
    if high.empty:
        print("  (none)")
    else:
        print(f"  {'date':<12} {'device':<28} {'anom':>5} "
              f"{'max':>5}  {'window':<12} {'sensors':<32}")
        for _, r in high.head(30).iterrows():
            print(f"  {r['date']:<12} {str(r['device'])[:28]:<28} "
                  f"{r['n_alerts']:>5} {r['max_score']:>5.2f}  "
                  f"{r['first_seen']}–{r['last_seen']:<10} "
                  f"{r['top_sensors'][:32]:<32}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts-dir", default="output")
    ap.add_argument("--out-dir", default="output/report")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--min-alerts", type=int, default=1)
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--device", default=None,
                    help="Filter to a single device (partial match)")
    args = ap.parse_args()

    files = collect_alert_files(args.alerts_dir,
                                args.start_date, args.end_date)
    if not files:
        print(f"No alert files found under {args.alerts_dir}")
        return

    alerts = load_alerts(files)
    print(f"Loaded {len(alerts):,} anomalies from {len(files)} file(s)")

    if args.min_score > 0:
        alerts = alerts[alerts["confidence_score"] >= args.min_score]
        print(f"After min-score {args.min_score}: {len(alerts):,}")
    if args.device:
        alerts = alerts[alerts["device"].astype(str)
                        .str.contains(args.device, na=False)]
        print(f"After device filter '{args.device}': {len(alerts):,}")

    if alerts.empty:
        print("Nothing left after filters.")
        return

    by_dd = aggregate_by_device_date(alerts)
    by_dd = by_dd[by_dd["n_alerts"] >= args.min_alerts]
    by_dev = aggregate_by_device_all_dates(alerts)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_dd = out_dir / "problem_report.csv"
    by_dd.to_csv(csv_dd, index=False)
    csv_dev = out_dir / "problem_report_by_device.csv"
    by_dev.to_csv(csv_dev, index=False)
    md = out_dir / "problem_report.md"
    write_markdown(by_dd, by_dev, md, args.min_score,
                   args.start_date, args.end_date)

    print_console(by_dd, by_dev, alerts)
    print(f"\nWrote:\n  {csv_dd}\n  {csv_dev}\n  {md}")


if __name__ == "__main__":
    main()
