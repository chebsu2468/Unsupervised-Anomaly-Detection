#!/usr/bin/env python
"""plot_alerts_gui.py — desktop viewer for HVAC anomalies.

Native Tkinter window with embedded matplotlib charts.
Chinese labels supported via system CJK fonts.
Scans run on a background thread so the UI stays responsive.
"""
import argparse
import re
import sys
import threading
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = [
    "PingFang HK", "PingFang TC", "PingFang SC",
    "Heiti TC", "Heiti SC",
    "Hiragino Sans GB",
    "Arial Unicode MS",
    "Microsoft JhengHei", "Microsoft YaHei",
    "Noto Sans CJK TC", "Noto Sans CJK SC",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk,
)
import tkinter as tk
from tkinter import ttk

from hvac_anomaly import DataIngestionEngine


def _check_cjk_fonts():
    try:
        from matplotlib import font_manager
        available = {f.name for f in font_manager.fontManager.ttflist}
        cjk = ["PingFang HK", "PingFang TC", "PingFang SC",
               "Heiti TC", "Heiti SC", "Hiragino Sans GB",
               "Arial Unicode MS", "Microsoft JhengHei",
               "Microsoft YaHei", "Noto Sans CJK TC",
               "Noto Sans CJK SC"]
        found = [f for f in cjk if f in available]
        if found:
            print(f"[font] CJK fonts available: {found[:3]}", flush=True)
        else:
            print("[font] WARNING: no CJK font found — Chinese will show as squares",
                  flush=True)
    except Exception as exc:
        print(f"[font] check failed: {exc}", flush=True)


_check_cjk_fonts()


COLORS = {
    "failure": "#e74c3c",
    "inefficiency": "#f39c12",
    "temporal": "#3498db",
    "silent": "#9b59b6",
    "unknown": "#7f8c8d",
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ANY_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


class AlertViewer:
    """Main window: folder/date picker, sensor list, chart, alert table."""

    def __init__(self, engine: DataIngestionEngine,
                 alerts_dir: str, threshold: float = 0.95,
                 initial_date: str = None):
        self.engine = engine
        self.alerts_dir = Path(alerts_dir)
        self.threshold = float(threshold)

        self.alerts_df = pd.DataFrame()
        self.raw_data = {}
        self.entries = []
        self.entry_map = {}
        self._scanning = False

        self._build_ui()
        self._refresh_date_combo()

        if initial_date:
            resolved = self._resolve_date(initial_date)
            self.date_var.set(resolved or initial_date)
        elif self.entries:
            self.date_var.set(self.entries[0]["display"])

        print(f"[init] {len(self.entries)} folder entries discovered", flush=True)
        for e in self.entries[:5]:
            print(f"       {e['display']}  →  date={e['date']}", flush=True)
        if len(self.entries) > 5:
            print(f"       ... and {len(self.entries) - 5} more", flush=True)

        if self.date_var.get():
            self.root.after(200, self._scan_current_date)
        else:
            self.status_var.set(
                "No folders under CSV_Output/. Check the path.")

    # ── UI ───────────────────────────────────────────────────────────

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title("HVAC Anomaly Viewer")
        self.root.geometry("1400x920")

        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)

        ttk.Label(top, text="Folder / date:").pack(side="left")
        self.date_var = tk.StringVar()
        self.date_combo = ttk.Combobox(
            top, textvariable=self.date_var, width=36)
        self.date_combo.pack(side="left", padx=4)
        self.date_combo.bind("<Return>",
                             lambda e: self._scan_current_date())
        self.date_combo.bind("<<ComboboxSelected>>",
                             lambda e: self._scan_current_date())

        self.scan_btn = ttk.Button(
            top, text="Scan", command=self._scan_current_date)
        self.scan_btn.pack(side="left", padx=(0, 6))

        ttk.Button(top, text="Refresh folders",
                   command=self._refresh_folders).pack(side="left", padx=(0, 12))

        ttk.Label(top, text="Min score:").pack(side="left")
        self.min_score_var = tk.DoubleVar(value=0.0)
        ttk.Entry(top, textvariable=self.min_score_var,
                  width=6).pack(side="left", padx=4)

        ttk.Label(top, text="Search:").pack(side="left", padx=(8, 0))
        self.search_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.search_var,
                  width=22).pack(side="left", padx=4)

        ttk.Button(top, text="Apply",
                   command=self._refresh_sensor_list).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="#555").pack(side="right", padx=8)

        panes = ttk.PanedWindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(panes)
        panes.add(left, weight=1)
        ttk.Label(left, text="Sensors (sorted by alert count)"
                  ).pack(anchor="w")

        self.sensor_tree = ttk.Treeview(
            left, columns=("n_alerts", "max_score"),
            show="tree headings", height=30)
        self.sensor_tree.heading("#0", text="Equipment / sensor")
        self.sensor_tree.heading("n_alerts", text="Alerts")
        self.sensor_tree.heading("max_score", text="Max")
        self.sensor_tree.column("#0", width=260)
        self.sensor_tree.column("n_alerts", width=60, anchor="e")
        self.sensor_tree.column("max_score", width=60, anchor="e")
        self.sensor_tree.pack(fill="both", expand=True)
        self.sensor_tree.bind("<<TreeviewSelect>>",
                              self._on_sensor_select)

        s_scroll = ttk.Scrollbar(left, orient="vertical",
                                 command=self.sensor_tree.yview)
        self.sensor_tree.configure(yscroll=s_scroll.set)
        s_scroll.pack(side="right", fill="y")

        right = ttk.Frame(panes)
        panes.add(right, weight=3)
        self.figure = Figure(figsize=(9, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right)
        self.toolbar.update()

        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", padx=8, pady=4)
        ttk.Label(bottom,
                  text="Alerts for selected sensor (top 200, by score)"
                  ).pack(anchor="w")

        self.alert_tree = ttk.Treeview(
            bottom,
            columns=("timestamp", "anomaly_type",
                     "confidence_score", "severity_level"),
            show="headings", height=6)
        for c, w in (("timestamp", 200), ("anomaly_type", 140),
                     ("confidence_score", 80), ("severity_level", 80)):
            self.alert_tree.heading(c, text=c.replace("_", " ").title())
            self.alert_tree.column(c, width=w, anchor="w")
        self.alert_tree.pack(fill="x")

    # ── folder discovery ─────────────────────────────────────────────

    def _discover_entries(self):
        entries = []
        seen_dates = set()
        base = Path(self.engine.base_path)
        if base.exists():
            for category in self.engine.categories:
                cat_dir = base / category
                if not cat_dir.exists():
                    continue
                for folder in sorted(cat_dir.iterdir()):
                    if not folder.is_dir():
                        continue
                    try:
                        if next(folder.glob("*.csv"), None) is None:
                            continue
                    except Exception:
                        continue
                    m = _ANY_DATE_RE.search(folder.name)
                    date = m.group(1) if m else None
                    entries.append({
                        "display": f"{category}/{folder.name}",
                        "folder_name": folder.name,
                        "date": date,
                        "category": category,
                    })
                    if date:
                        seen_dates.add(date)

        if self.alerts_dir.exists():
            for p in self.alerts_dir.rglob("alerts_*.csv"):
                m = re.search(r"alerts_(\d{4}-\d{2}-\d{2})\.csv", p.name)
                if m and m.group(1) not in seen_dates:
                    date = m.group(1)
                    entries.append({
                        "display": f"[alerts] {date}",
                        "folder_name": None,
                        "date": date,
                        "category": None,
                    })
                    seen_dates.add(date)

        entries.sort(key=lambda e: (e["date"] or "9999-99-99",
                                     e["category"] or "zzz"))
        return entries

    def _refresh_date_combo(self):
        self.entries = self._discover_entries()
        self.entry_map = {e["display"]: e for e in self.entries}
        displays = [e["display"] for e in self.entries]
        self.date_combo["values"] = displays
        print(f"[folders] {len(self.entries)} entries", flush=True)

    def _refresh_folders(self):
        self._refresh_date_combo()
        self.status_var.set(
            f"Refreshed: {len(self.entries)} folders discovered")

    def _resolve_date(self, text):
        text = (text or "").strip()
        if not text:
            return None
        if _DATE_RE.match(text):
            return text
        if text in self.entry_map:
            return self.entry_map[text].get("date")
        m = _ANY_DATE_RE.search(text)
        return m.group(1) if m else None

    def _load_alerts_for_date(self, date):
        dfs = []
        for p in self.alerts_dir.rglob(f"alerts_{date}.csv"):
            try:
                df = pd.read_csv(p)
                if not df.empty:
                    dfs.append(df)
            except Exception as exc:
                print(f"[warn] could not read {p}: {exc}", flush=True)
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

    def _has_alerts_df(self):
        return (not self.alerts_df.empty
                and "equipment_id" in self.alerts_df.columns)

    # ── threaded scan ────────────────────────────────────────────────

    def _scan_current_date(self):
        if self._scanning:
            return
        text = self.date_var.get().strip()
        date = self._resolve_date(text)
        if not date:
            self.status_var.set(
                f"Invalid date/folder: '{text}'  "
                f"(expected YYYY-MM-DD or a folder from the list)")
            return

        self._scanning = True
        self.scan_btn.config(state="disabled")
        self.status_var.set(f"Scanning {date}...  (loading alerts + raw data)")
        print(f"[scan] start: {date}  (text={text!r})", flush=True)

        threading.Thread(
            target=self._do_scan, args=(date,), daemon=True).start()

    def _do_scan(self, date):
        try:
            alerts = self._load_alerts_for_date(date)
            raw = self.engine.ingest_data(date, date)
            print(f"[scan] done:  date={date}  alerts={len(alerts)}  "
                  f"raw={len(raw)}", flush=True)
            self.root.after(0, self._scan_done, date, alerts, raw, None)
        except Exception as exc:
            print(f"[scan] error: {exc}", flush=True)
            traceback.print_exc()
            self.root.after(0, self._scan_done, date, None, None, exc)

    def _scan_done(self, date, alerts, raw, error):
        self._scanning = False
        self.scan_btn.config(state="normal")

        if error is not None:
            self.status_var.set(f"Error scanning {date}: {error}")
            return

        self.alerts_df = alerts if alerts is not None else pd.DataFrame()
        self.raw_data = raw or {}

        # update status first so even if plotting fails, user sees count
        n_alerts = len(self.alerts_df)
        n_raw = len(self.raw_data)
        if n_alerts == 0 and n_raw > 0:
            self.status_var.set(
                f"{date}: 0 alerts · {n_raw} sensors (raw only)")
        elif n_alerts > 0:
            self.status_var.set(
                f"{date}: {n_alerts} alerts · {n_raw} sensors")
        else:
            self.status_var.set(f"{date}: no data found")

        try:
            self._refresh_sensor_list()
            self.figure.clear()
            self.canvas.draw_idle()
            for item in self.alert_tree.get_children():
                self.alert_tree.delete(item)

            children = self.sensor_tree.get_children()
            if children:
                first = children[0]
                self.sensor_tree.selection_set(first)
                self.sensor_tree.focus(first)
                self._on_sensor_select(None)
            else:
                self.figure.clear()
                ax = self.figure.add_subplot(111)
                ax.text(0.5, 0.5, f"No sensor data for {date}",
                        ha="center", va="center",
                        transform=ax.transAxes, color="#888", fontsize=13)
                ax.axis("off")
                self.canvas.draw_idle()
        except Exception as exc:
            print(f"[scan_done] plot error: {exc}", flush=True)
            traceback.print_exc()

    # ── sensor list ──────────────────────────────────────────────────

    def _refresh_sensor_list(self):
        try:
            min_score = float(self.min_score_var.get())
        except Exception:
            min_score = 0.0
        search = self.search_var.get().strip().lower()

        for item in self.sensor_tree.get_children():
            self.sensor_tree.delete(item)

        alert_summary = {}
        if self._has_alerts_df():
            filtered = self.alerts_df[
                self.alerts_df["confidence_score"] >= min_score]
            if search:
                filtered = filtered[
                    filtered["equipment_id"].astype(str)
                            .str.lower().str.contains(search, na=False)]
            if not filtered.empty:
                grouped = (
                    filtered.groupby("equipment_id")
                    .agg(n_alerts=("confidence_score", "count"),
                         max_score=("confidence_score", "max"))
                    .reset_index()
                )
                for _, row in grouped.iterrows():
                    alert_summary[str(row["equipment_id"])] = {
                        "n_alerts": int(row["n_alerts"]),
                        "max_score": float(row["max_score"]),
                    }

        all_ids = set(self.raw_data.keys()) if self.raw_data else set()
        all_ids.update(alert_summary.keys())
        if not all_ids:
            return

        def sort_key(eq):
            info = alert_summary.get(eq, {})
            return (-info.get("n_alerts", 0),
                    -info.get("max_score", 0.0),
                    eq)

        for eq_id in sorted(all_ids, key=sort_key):
            info = alert_summary.get(eq_id)
            if info is None and (min_score > 0 or search):
                continue
            n = info["n_alerts"] if info else 0
            mx = info["max_score"] if info else 0.0
            self.sensor_tree.insert(
                "", "end", iid=str(eq_id),
                text=str(eq_id)[:42],
                values=(n, f"{mx:.3f}"),
            )

    # ── selection → plot ─────────────────────────────────────────────

    def _on_sensor_select(self, event):
        sel = self.sensor_tree.selection()
        if not sel:
            return
        eq_id = sel[0]
        try:
            self._plot_sensor(eq_id)
            self._populate_alert_table(eq_id)
        except Exception as exc:
            print(f"[plot] error for {eq_id}: {exc}", flush=True)
            traceback.print_exc()

    def _plot_sensor(self, eq_id):
        self.figure.clear()
        ax1 = self.figure.add_subplot(211)
        ax2 = self.figure.add_subplot(212, sharex=ax1)

        # Safely get alerts for this sensor (alerts_df may be empty)
        if self._has_alerts_df():
            eq_alerts = self.alerts_df[
                self.alerts_df["equipment_id"] == eq_id].copy()
        else:
            eq_alerts = pd.DataFrame()

        raw = self.raw_data.get(eq_id)

        if "::" in str(eq_id):
            equipment, sensor = str(eq_id).split("::", 1)
        else:
            equipment, sensor = str(eq_id), ""

        type_counts = ""
        if not eq_alerts.empty and "anomaly_type" in eq_alerts.columns:
            cnt = eq_alerts["anomaly_type"].fillna("unknown").value_counts()
            if len(cnt):
                type_counts = "   " + ", ".join(
                    f"{k}×{v}" for k, v in cnt.items())

        # Top panel: raw value + anomaly markers
        df = None
        if raw is not None and not raw.empty:
            df = raw.sort_values("timestamp").copy()
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], errors="coerce", format="mixed")
            df = df.dropna(subset=["timestamp", "value"])
            if not df.empty:
                ax1.plot(df["timestamp"], df["value"],
                         color="#2c3e50", linewidth=1.2, label="value")
                val_map = dict(zip(df["timestamp"], df["value"]))
            else:
                val_map = {}
        else:
            val_map = {}

        if not val_map:
            ax1.text(0.5, 0.5, "No raw data",
                     transform=ax1.transAxes, ha="center", color="#888")
        else:
            if not eq_alerts.empty:
                eq_alerts["timestamp"] = pd.to_datetime(
                    eq_alerts["timestamp"], errors="coerce", format="mixed")
                eq_alerts["value"] = eq_alerts["timestamp"].map(val_map)
                plotted = eq_alerts.dropna(subset=["value"])
                for typ, grp in plotted.groupby(
                        plotted["anomaly_type"].fillna("unknown")):
                    color = COLORS.get(typ, "#7f8c8d")
                    ax1.scatter(grp["timestamp"], grp["value"],
                                color=color, marker="x", s=55,
                                linewidths=1.6, label=f"alert:{typ}",
                                zorder=5)

        title = (f"Equipment: {equipment}\n"
                 f"Sensor:    {sensor}{type_counts}")
        ax1.set_title(title, fontsize=10, loc="left", pad=10)
        ax1.set_ylabel("value")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(alpha=0.3)

        # Bottom panel: score curve + threshold
        if not eq_alerts.empty and "confidence_score" in eq_alerts.columns:
            eq_sorted = eq_alerts.sort_values("timestamp")
            ax2.plot(eq_sorted["timestamp"],
                     eq_sorted["confidence_score"],
                     marker="o", markersize=4, color="#7f8c8d",
                     linestyle="--", linewidth=1, label="score")
        else:
            ax2.text(0.5, 0.5,
                     "no alerts/scores for this sensor on this date",
                     ha="center", va="center", transform=ax2.transAxes,
                     color="#aaa", fontsize=10)
        ax2.axhline(self.threshold, color="#e74c3c", linestyle="--",
                    linewidth=1,
                    label=f"threshold={self.threshold:.3f}")
        ax2.set_ylabel("score")
        ax2.set_xlabel("time  (HH:MM)")
        ax2.set_ylim(0, 1.05)
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(alpha=0.3)

        # Adaptive HH:MM ticks
        t_min = t_max = None
        if df is not None and not df.empty:
            t_min, t_max = df["timestamp"].min(), df["timestamp"].max()
        elif not eq_alerts.empty and "timestamp" in eq_alerts.columns:
            t_min, t_max = (eq_alerts["timestamp"].min(),
                            eq_alerts["timestamp"].max())

        if (t_min is not None and t_max is not None
                and pd.notna(t_min) and pd.notna(t_max)):
            span_hours = (t_max - t_min).total_seconds() / 3600.0
            if span_hours > 24:
                step = max(1, int(span_hours / 24 / 6))
                major = mdates.HourLocator(interval=step)
                fmt = "%m-%d %H:%M"
                minor = mdates.MinuteLocator(interval=30)
            elif span_hours > 8:
                major = mdates.HourLocator(interval=2)
                fmt = "%H:%M"
                minor = mdates.MinuteLocator(interval=30)
            elif span_hours > 2:
                major = mdates.HourLocator(interval=1)
                fmt = "%H:%M"
                minor = mdates.MinuteLocator(interval=15)
            else:
                major = mdates.MinuteLocator(interval=30)
                fmt = "%H:%M"
                minor = mdates.MinuteLocator(interval=5)
            for ax in (ax1, ax2):
                ax.xaxis.set_major_locator(major)
                ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
                ax.xaxis.set_minor_locator(minor)
                ax.tick_params(axis="x", labelsize=9, rotation=30)

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _populate_alert_table(self, eq_id):
        for item in self.alert_tree.get_children():
            self.alert_tree.delete(item)
        if not self._has_alerts_df():
            return
        eq_alerts = self.alerts_df[
            self.alerts_df["equipment_id"] == eq_id
        ].sort_values("confidence_score", ascending=False)
        for _, row in eq_alerts.head(200).iterrows():
            self.alert_tree.insert("", "end", values=(
                str(row.get("timestamp", "")),
                row.get("anomaly_type", ""),
                f"{float(row.get('confidence_score', 0)):.3f}",
                row.get("severity_level", ""),
            ))

    def run(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts-dir", default="output")
    ap.add_argument("--source-dir", default="CSV_Output")
    ap.add_argument("--categories", default="AMB,EXH,MAL")
    ap.add_argument("--date", default=None)
    ap.add_argument("--threshold", type=float, default=0.95)
    args = ap.parse_args()

    engine = DataIngestionEngine(
        args.source_dir,
        [c.strip() for c in args.categories.split(",")])

    viewer = AlertViewer(
        engine=engine,
        alerts_dir=args.alerts_dir,
        threshold=args.threshold,
        initial_date=args.date,
    )
    viewer.run()


if __name__ == "__main__":
    main()
