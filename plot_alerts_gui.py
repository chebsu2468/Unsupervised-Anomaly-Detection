#!/usr/bin/env python
"""plot_alerts_gui.py — desktop viewer: Date → Target CSV → Checkbox sensors → Chart.

Binary classification: each point is either "anomaly" or "none".
"""
import argparse
import json
import re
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
import scan_date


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


CHECKED = "☑"
UNCHECKED = "☐"

# Binary classification — single color for all anomaly markers
ANOMALY_COLOR = "#e74c3c"
ANOMALY_LABEL = "anomaly"
LABEL_ANOMALY = "anomaly"
LABEL_NONE = "none"

LINE_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#2980b9", "#27ae60", "#e67e22", "#8e44ad", "#c0392b",
]

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ANY_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _split_eq(eq_id):
    s = str(eq_id)
    if "::" in s:
        return s.split("::", 1)
    return s, ""


class AlertViewer:
    def __init__(self, engine: DataIngestionEngine,
                 alerts_dir: str, threshold: float = 0.95,
                 initial_date: str = None):
        self.engine = engine
        self.alerts_dir = Path(alerts_dir)
        self.threshold = float(threshold)

        self.alerts_df = pd.DataFrame()
        self.scores_df = pd.DataFrame()
        self.raw_data = {}
        self.meta = {}
        self.entries = []
        self.entry_map = {}
        self._scanning = False

        self.selected_csv_key = None
        self.csv_info = {}
        self.checked_sensors = set()

        self._build_ui()
        self._refresh_date_combo()

        if initial_date:
            resolved = self._resolve_date(initial_date)
            self.date_var.set(resolved or initial_date)
        elif self.entries:
            self.date_var.set(self.entries[0]["display"])

        print(f"[init] {len(self.entries)} folder entries discovered", flush=True)
        if self.date_var.get():
            self.root.after(200, self._scan_current_date)
        else:
            self.status_var.set(
                "No folders under CSV_Output/. Check the path.")

    # ── UI ───────────────────────────────────────────────────────────

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title(
            "HVAC Anomaly Viewer — Date → Target CSV → Checkbox sensors → Chart")
        self.root.geometry("1520x960")

        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)

        ttk.Label(top, text="1. Date / folder:").pack(side="left")
        self.date_var = tk.StringVar()
        self.date_combo = ttk.Combobox(
            top, textvariable=self.date_var, width=38)
        self.date_combo.pack(side="left", padx=4)
        self.date_combo.bind("<Return>", lambda e: self._scan_current_date())
        self.date_combo.bind("<<ComboboxSelected>>",
                             lambda e: self._scan_current_date())

        self.scan_btn = ttk.Button(
            top, text="Scan date", command=self._scan_current_date)
        self.scan_btn.pack(side="left", padx=(0, 6))

        ttk.Button(top, text="Refresh folders",
                   command=self._refresh_folders).pack(side="left", padx=(0, 8))

        self.auto_run_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Auto-run detection if missing",
                        variable=self.auto_run_var).pack(side="left", padx=(0, 10))

        ttk.Label(top, text="Min score:").pack(side="left")
        self.min_score_var = tk.DoubleVar(value=0.0)
        ttk.Entry(top, textvariable=self.min_score_var,
                  width=5).pack(side="left", padx=3)

        ttk.Label(top, text="Search:").pack(side="left", padx=(6, 0))
        self.search_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.search_var,
                  width=16).pack(side="left", padx=3)

        ttk.Button(top, text="Apply",
                   command=self._apply_filters).pack(side="left", padx=3)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(top, textvariable=self.status_var,
                  foreground="#555").pack(side="right", padx=6)

        main_pane = ttk.PanedWindow(self.root, orient="horizontal")
        main_pane.pack(fill="both", expand=True, padx=8, pady=4)

        left_pane = ttk.PanedWindow(main_pane, orient="vertical")
        main_pane.add(left_pane, weight=1)

        # Target CSV list
        csv_frame = ttk.Frame(left_pane)
        left_pane.add(csv_frame, weight=2)
        ttk.Label(csv_frame,
                  text="2. Target CSV (choose device file)").pack(anchor="w")

        self.csv_tree = ttk.Treeview(
            csv_frame,
            columns=("n_sensors", "n_alerts", "max_score"),
            show="tree headings", height=14)
        self.csv_tree.heading("#0", text="Target CSV")
        self.csv_tree.heading("n_sensors", text="Cols")
        self.csv_tree.heading("n_alerts", text="Anomalies")
        self.csv_tree.heading("max_score", text="Max")
        self.csv_tree.column("#0", width=210)
        self.csv_tree.column("n_sensors", width=42, anchor="e")
        self.csv_tree.column("n_alerts", width=60, anchor="e")
        self.csv_tree.column("max_score", width=52, anchor="e")
        self.csv_tree.pack(fill="both", expand=True)
        self.csv_tree.bind("<<TreeviewSelect>>", self._on_csv_select)

        # Sensor checkbox list
        sensor_frame = ttk.Frame(left_pane)
        left_pane.add(sensor_frame, weight=1)

        header = ttk.Frame(sensor_frame)
        header.pack(fill="x")
        ttk.Label(header,
                  text="3. Sensors (☑ tick to show in chart)").pack(side="left")
        ttk.Button(header, text="Overview", width=9,
                   command=self._show_csv_overview).pack(side="right", padx=1)
        ttk.Button(header, text="None", width=5,
                   command=self._uncheck_all_sensors).pack(side="right", padx=1)
        ttk.Button(header, text="All", width=4,
                   command=self._check_all_sensors).pack(side="right", padx=1)

        self.sensor_tree = ttk.Treeview(
            sensor_frame,
            columns=("check", "sensor", "n_alerts", "max_score"),
            show="headings", height=10)
        self.sensor_tree.heading("check", text="")
        self.sensor_tree.heading("sensor", text="Sensor")
        self.sensor_tree.heading("n_alerts", text="Anomalies")
        self.sensor_tree.heading("max_score", text="Max")
        self.sensor_tree.column("check", width=28, anchor="center")
        self.sensor_tree.column("sensor", width=185)
        self.sensor_tree.column("n_alerts", width=56, anchor="e")
        self.sensor_tree.column("max_score", width=52, anchor="e")
        self.sensor_tree.pack(fill="both", expand=True)
        self.sensor_tree.bind("<Button-1>", self._on_sensor_tree_click)

        # Chart
        right = ttk.Frame(main_pane)
        main_pane.add(right, weight=3)

        self.figure = Figure(figsize=(10, 6.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right)
        self.toolbar.update()

        # Alert table — 4 columns (anomaly_type omitted, always "anomaly")
        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", padx=8, pady=4)
        self.alert_title_var = tk.StringVar(
            value="Anomalies for chosen CSV (top 200, by score)")
        ttk.Label(bottom, textvariable=self.alert_title_var).pack(anchor="w")

        self.alert_tree = ttk.Treeview(
            bottom,
            columns=("timestamp", "equipment_id",
                     "confidence_score", "severity_level"),
            show="headings", height=5)
        for c, w in (("timestamp", 180), ("equipment_id", 300),
                     ("confidence_score", 90), ("severity_level", 90)):
            self.alert_tree.heading(c, text=c.replace("_", " ").title())
            self.alert_tree.column(c, width=w, anchor="w")
        self.alert_tree.pack(fill="x")

    # ── folder/date discovery ────────────────────────────────────────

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
            scores_dir = self.alerts_dir / "scores"
            if scores_dir.exists():
                for p in scores_dir.glob("scores_*.csv"):
                    m = re.search(r"scores_(\d{4}-\d{2}-\d{2})\.csv", p.name)
                    if m and m.group(1) not in seen_dates:
                        date = m.group(1)
                        entries.append({
                            "display": f"[scored] {date}",
                            "folder_name": None, "date": date, "category": None})
                        seen_dates.add(date)
            for p in self.alerts_dir.rglob("alerts_*.csv"):
                m = re.search(r"alerts_(\d{4}-\d{2}-\d{2})\.csv", p.name)
                if m and m.group(1) not in seen_dates:
                    date = m.group(1)
                    entries.append({
                        "display": f"[alerts] {date}",
                        "folder_name": None, "date": date, "category": None})
                    seen_dates.add(date)

        entries.sort(key=lambda e: (e["date"] or "9999-99-99",
                                     e["category"] or "zzz"))
        return entries

    def _refresh_date_combo(self):
        self.entries = self._discover_entries()
        self.entry_map = {e["display"]: e for e in self.entries}
        self.date_combo["values"] = [e["display"] for e in self.entries]
        print(f"[folders] {len(self.entries)} entries", flush=True)

    def _refresh_folders(self):
        self._refresh_date_combo()
        self.status_var.set(f"Refreshed: {len(self.entries)} folders")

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

    def _outputs_exist(self, date: str) -> bool:
        scores_dir = self.alerts_dir / "scores"
        return ((scores_dir / f"scores_{date}.csv").exists()
                and (scores_dir / f"meta_{date}.json").exists())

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
        return self._enrich_df(pd.concat(dfs, ignore_index=True))

    def _load_scores_for_date(self, date):
        scores_dir = self.alerts_dir / "scores"
        direct = scores_dir / f"scores_{date}.csv"
        candidates = [direct] if direct.exists() else list(
            self.alerts_dir.rglob(f"scores_{date}.csv"))
        for c in candidates:
            try:
                df = pd.read_csv(c)
                if df.empty:
                    return df
                return self._enrich_df(df)
            except Exception as exc:
                print(f"[warn] could not read scores {c}: {exc}", flush=True)
        return pd.DataFrame()

    def _load_meta_for_date(self, date):
        scores_dir = self.alerts_dir / "scores"
        direct = scores_dir / f"meta_{date}.json"
        candidates = [direct] if direct.exists() else list(
            self.alerts_dir.rglob(f"meta_{date}.json"))
        for c in candidates:
            try:
                with open(c, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except Exception:
                continue
        return {}

    def _enrich_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame() if df is None else df
        df = df.copy()
        if "equipment_id" not in df.columns:
            return df

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(
                df["timestamp"], errors="coerce", format="mixed")

        eq_series = df["equipment_id"].astype(str)
        if "device" not in df.columns or "sensor" not in df.columns:
            split = eq_series.str.split("::", n=1, expand=True)
            df["device"] = split[0]
            df["sensor"] = split[1].fillna("") if split.shape[1] > 1 else ""
        if "category" not in df.columns:
            df["category"] = ""
        df["category"] = df["category"].fillna("").astype(str)

        df["csv_key"] = df["category"] + "::" + df["device"]
        df["csv_display"] = np.where(
            df["category"].str.len() > 0,
            df["category"] + "/" + df["device"] + ".csv",
            df["device"] + ".csv",
        )
        if "is_alert" in df.columns:
            df["is_alert"] = df["is_alert"].astype(str).str.lower().isin(
                ("true", "1", "1.0"))
        for col in ("value", "normalized_score", "confidence_score"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "anomaly_type" in df.columns:
            # Binary normalization: collapse legacy types to "anomaly" / "none"
            df["anomaly_type"] = df["anomaly_type"].fillna(LABEL_NONE).astype(str)
            df["anomaly_type"] = df["anomaly_type"].apply(
                lambda v: LABEL_NONE
                if str(v).lower() in ("none", "normal", "unknown", "")
                else LABEL_ANOMALY
            )
        return df

    # ── scan ─────────────────────────────────────────────────────────

    def _scan_current_date(self):
        if self._scanning:
            return
        text = self.date_var.get().strip()
        date = self._resolve_date(text)
        if not date:
            self.status_var.set(f"Invalid date/folder: '{text}'")
            return

        self._scanning = True
        self.scan_btn.config(state="disabled")
        self.status_var.set(f"Scanning {date}...")
        print(f"[scan] start: {date}  (text={text!r})", flush=True)

        threading.Thread(
            target=self._do_scan, args=(date,), daemon=True).start()

    def _do_scan(self, date):
        try:
            if self.auto_run_var.get() and not self._outputs_exist(date):
                self.root.after(0, lambda d=date: self.status_var.set(
                    f"Running detection for {d}... (loading/training)"))
                print(f"[scan] auto-running detection for {date} ...",
                      flush=True)
                project_root = Path(self.engine.base_path).resolve().parent
                scan_date.run_date(
                    date,
                    source_dir=str(Path(self.engine.base_path).resolve()),
                    output_dir=str(self.alerts_dir.resolve()),
                    model_dir=str(project_root / "models"),
                    log=lambda m: print(m, flush=True),
                )

            alerts = self._load_alerts_for_date(date)
            scores = self._load_scores_for_date(date)
            meta = self._load_meta_for_date(date)

            if not scores.empty:
                raw = {}
            else:
                print(f"[scan] no scores CSV; ingesting raw data for {date}...",
                      flush=True)
                raw = self.engine.ingest_data(date, date)

            print(f"[scan] loaded: alerts={len(alerts)} "
                  f"scores={len(scores)} raw={len(raw)}", flush=True)
            self.root.after(0, self._scan_done,
                            date, alerts, raw, scores, meta, None)
        except Exception as exc:
            print(f"[scan] error: {exc}", flush=True)
            traceback.print_exc()
            self.root.after(0, self._scan_done,
                            date, None, None, None, None, exc)

    def _scan_done(self, date, alerts, raw, scores, meta, error):
        self._scanning = False
        self.scan_btn.config(state="normal")

        if error is not None:
            self.status_var.set(f"Error scanning {date}: {error}")
            return

        self.alerts_df = alerts if alerts is not None else pd.DataFrame()
        self.raw_data = raw or {}
        self.scores_df = scores if scores is not None else pd.DataFrame()
        self.meta = meta or {}

        if self.meta.get("threshold") is not None:
            try:
                self.threshold = float(self.meta["threshold"])
            except Exception:
                pass

        self.selected_csv_key = None
        self.checked_sensors = set()

        try:
            self._refresh_csv_list()
            n_csv = len(self.csv_tree.get_children())
            n_sensors = self._count_sensors()
            n_alerts = len(self.alerts_df)
            self.status_var.set(
                f"{date}: {n_alerts} anomalies · {n_csv} CSVs · "
                f"{n_sensors} sensors · thr={self.threshold:.3f}")

            children = self.csv_tree.get_children()
            if children:
                first = children[0]
                self.csv_tree.selection_set(first)
                self.csv_tree.focus(first)
                self._on_csv_select(None)
            else:
                self._show_message(
                    f"No CSV data for {date}.\n"
                    f"Check CSV_Output/ or enable Auto-run detection.")
            print(f"[scan] ui ready: {n_csv} CSVs, {n_sensors} sensors",
                  flush=True)
        except Exception as exc:
            print(f"[scan_done] ui error: {exc}", flush=True)
            traceback.print_exc()

    def _count_sensors(self):
        if not self.scores_df.empty and "equipment_id" in self.scores_df.columns:
            return self.scores_df["equipment_id"].nunique()
        return len(self.raw_data)

    # ── CSV list ─────────────────────────────────────────────────────

    def _build_csv_info(self):
        info = {}

        def ensure(csv_key, display, category, device):
            if csv_key not in info:
                info[csv_key] = {
                    "csv_key": csv_key, "display": display,
                    "category": category, "device": device,
                    "sensors": set(), "n_rows": 0,
                    "n_alerts": 0, "max_score": 0.0,
                    "alert_map": {}, "score_map": {},
                }
            return info[csv_key]

        if not self.scores_df.empty and "equipment_id" in self.scores_df.columns:
            for eq_id, grp in self.scores_df.groupby("equipment_id"):
                device, sensor = _split_eq(eq_id)
                row0 = grp.iloc[0]
                cat = str(row0.get("category", "") or "")
                csv_key = f"{cat}::{device}"
                display = f"{cat}/{device}.csv" if cat else f"{device}.csv"
                rec = ensure(csv_key, display, cat, device)
                rec["sensors"].add(str(eq_id))
                rec["n_rows"] += len(grp)
                if "normalized_score" in grp.columns:
                    s_max = float(grp["normalized_score"].max())
                    if pd.notna(s_max):
                        rec["max_score"] = max(rec["max_score"], s_max)
                    rec["score_map"][str(eq_id)] = {
                        "max": s_max,
                        "alerts": int(grp["is_alert"].sum())
                        if "is_alert" in grp.columns else 0,
                    }

        if self.raw_data:
            existing = (set(self.scores_df["equipment_id"].astype(str).unique())
                        if not self.scores_df.empty
                        and "equipment_id" in self.scores_df.columns
                        else set())
            for eq_id, df in self.raw_data.items():
                if str(eq_id) in existing:
                    continue
                device, sensor = _split_eq(eq_id)
                cat = ""
                if df is not None and not df.empty and "category" in df.columns:
                    cat = str(df["category"].iloc[0] or "")
                csv_key = f"{cat}::{device}"
                display = f"{cat}/{device}.csv" if cat else f"{device}.csv"
                rec = ensure(csv_key, display, cat, device)
                rec["sensors"].add(str(eq_id))
                rec["n_rows"] += (len(df) if df is not None else 0)

        if not self.alerts_df.empty and "equipment_id" in self.alerts_df.columns:
            for _, row in self.alerts_df.iterrows():
                eq_id = str(row["equipment_id"])
                device, sensor = _split_eq(eq_id)
                cat = str(row.get("category", "") or "")
                csv_key = f"{cat}::{device}"
                display = f"{cat}/{device}.csv" if cat else f"{device}.csv"
                rec = ensure(csv_key, display, cat, device)
                rec["sensors"].add(eq_id)
                rec["n_alerts"] += 1
                try:
                    score = float(row.get("confidence_score", 0))
                except Exception:
                    score = 0.0
                rec["max_score"] = max(rec["max_score"], score)
                rec["alert_map"][eq_id] = rec["alert_map"].get(eq_id, 0) + 1

        return info

    def _refresh_csv_list(self):
        self.csv_info = self._build_csv_info()
        for item in self.csv_tree.get_children():
            self.csv_tree.delete(item)

        try:
            min_score = float(self.min_score_var.get())
        except Exception:
            min_score = 0.0
        search = self.search_var.get().strip().lower()

        rows = []
        for csv_key, rec in self.csv_info.items():
            display = rec["display"]
            if search and search not in display.lower():
                continue
            if min_score > 0 and rec["max_score"] < min_score:
                continue
            rows.append(rec)

        rows.sort(key=lambda r: (-r["n_alerts"], -r["max_score"],
                                 r["display"]))
        for rec in rows:
            self.csv_tree.insert(
                "", "end", iid=rec["csv_key"],
                text=rec["display"][:32],
                values=(len(rec["sensors"]), rec["n_alerts"],
                        f"{rec['max_score']:.3f}"),
            )

    def _apply_filters(self):
        self._refresh_csv_list()
        children = self.csv_tree.get_children()
        if self.selected_csv_key in children:
            self.csv_tree.selection_set(self.selected_csv_key)
            self._on_csv_select(None)
        elif children:
            self.csv_tree.selection_set(children[0])
            self._on_csv_select(None)

    # ── CSV selection ────────────────────────────────────────────────

    def _on_csv_select(self, event):
        sel = self.csv_tree.selection()
        if not sel:
            return
        csv_key = sel[0]
        new_csv = (csv_key != self.selected_csv_key)
        self.selected_csv_key = csv_key
        rec = self.csv_info.get(csv_key)
        if rec is None:
            return
        try:
            if new_csv:
                self.checked_sensors = set(str(x) for x in rec["sensors"])
            self._refresh_sensor_list(rec)
            self._plot_csv(csv_key)
            self._populate_alert_table(rec["sensors"])
        except Exception as exc:
            print(f"[csv_select] error for {csv_key}: {exc}", flush=True)
            traceback.print_exc()

    def _refresh_sensor_list(self, rec):
        for item in self.sensor_tree.get_children():
            self.sensor_tree.delete(item)
        eq_ids = sorted(str(x) for x in rec["sensors"])
        rows = []
        for eq_id in eq_ids:
            device, sensor = _split_eq(eq_id)
            n_alerts = rec["alert_map"].get(eq_id, 0)
            max_s = rec["score_map"].get(eq_id, {}).get("max", 0.0)
            if not max_s and not self.alerts_df.empty:
                sub = self.alerts_df[
                    self.alerts_df["equipment_id"].astype(str) == eq_id]
                if not sub.empty and "confidence_score" in sub.columns:
                    max_s = float(sub["confidence_score"].max())
            rows.append((eq_id, sensor or eq_id, n_alerts, max_s))
        rows.sort(key=lambda t: (-t[2], -t[3], t[1]))
        for eq_id, label, n_alerts, max_s in rows:
            mark = CHECKED if eq_id in self.checked_sensors else UNCHECKED
            self.sensor_tree.insert(
                "", "end", iid=eq_id,
                values=(mark, label[:26], n_alerts, f"{max_s:.3f}"),
            )

    # ── checkbox interaction ─────────────────────────────────────────

    def _on_sensor_tree_click(self, event):
        region = self.sensor_tree.identify_region(event.x, event.y)
        if region not in ("cell", "tree"):
            return
        column = self.sensor_tree.identify_column(event.x)
        row_id = self.sensor_tree.identify_row(event.y)
        if not row_id:
            return
        if column == "#1":
            if row_id in self.checked_sensors:
                self.checked_sensors.discard(row_id)
            else:
                self.checked_sensors.add(row_id)
            self._update_sensor_checkbox(row_id)
            if self.selected_csv_key:
                try:
                    self._plot_csv(self.selected_csv_key)
                except Exception as exc:
                    print(f"[check] plot error: {exc}", flush=True)
            return "break"

    def _update_sensor_checkbox(self, eq_id):
        mark = CHECKED if eq_id in self.checked_sensors else UNCHECKED
        try:
            vals = list(self.sensor_tree.item(eq_id, "values"))
            if not vals:
                return
            vals[0] = mark
            self.sensor_tree.item(eq_id, values=vals)
        except Exception:
            pass

    def _check_all_sensors(self):
        if self.selected_csv_key and self.selected_csv_key in self.csv_info:
            rec = self.csv_info[self.selected_csv_key]
            self.checked_sensors = set(str(x) for x in rec["sensors"])
            for eq_id in self.sensor_tree.get_children():
                self._update_sensor_checkbox(eq_id)
            self._plot_csv(self.selected_csv_key)

    def _uncheck_all_sensors(self):
        self.checked_sensors = set()
        for eq_id in self.sensor_tree.get_children():
            self._update_sensor_checkbox(eq_id)
        if self.selected_csv_key:
            self._plot_csv(self.selected_csv_key)

    def _show_csv_overview(self):
        if self.selected_csv_key:
            self._plot_csv(self.selected_csv_key)

    # ── Data access helpers ──────────────────────────────────────────

    def _scores_for_csv(self, csv_key):
        if self.scores_df.empty or "csv_key" not in self.scores_df.columns:
            return pd.DataFrame()
        return self.scores_df[self.scores_df["csv_key"] == csv_key].copy()

    def _alerts_for_csv(self, csv_key):
        if self.alerts_df.empty or "csv_key" not in self.alerts_df.columns:
            return pd.DataFrame()
        return self.alerts_df[self.alerts_df["csv_key"] == csv_key].copy()

    # ── Plot: CSV evaluation of checked sensors ──────────────────────

    def _plot_csv(self, csv_key):
        rec = self.csv_info.get(csv_key)
        if rec is None:
            return
        csv_scores = self._scores_for_csv(csv_key)
        csv_alerts = self._alerts_for_csv(csv_key)

        self.figure.clear()

        all_sensors = sorted(str(x) for x in rec["sensors"])
        color_map = {eq: LINE_COLORS[i % len(LINE_COLORS)]
                     for i, eq in enumerate(all_sensors)}
        sensors = sorted([eq for eq in all_sensors
                          if eq in self.checked_sensors])

        if not sensors:
            self._show_message(
                f"No sensors checked for {rec['display']}.\n"
                f"Tick ☐ checkboxes in the sensor list to display them.")
            return

        ax1 = self.figure.add_subplot(211)
        ax2 = self.figure.add_subplot(212, sharex=ax1)

        n_alerts = len(csv_alerts) if not csv_alerts.empty else rec["n_alerts"]

        if not csv_scores.empty and "equipment_id" in csv_scores.columns:
            csv_scores = csv_scores[
                csv_scores["equipment_id"].astype(str).isin(sensors)]

            ylabel = "value"
            anomaly_label_added = False
            for eq_id, grp in csv_scores.groupby("equipment_id"):
                grp = grp.sort_values("timestamp")
                device, sensor = _split_eq(eq_id)
                color = color_map.get(str(eq_id), "#3498db")
                vals = grp["value"].astype(float)
                if len(sensors) == 1:
                    y = vals
                    ylabel = "value"
                else:
                    std = vals.std(ddof=0)
                    mean = vals.mean()
                    y = (vals - mean) / (std if std and std > 1e-12 else 1.0)
                    ylabel = "value (z-score per sensor)"

                ax1.plot(grp["timestamp"], y,
                         color=color, linewidth=1.1, alpha=0.9,
                         label=sensor or str(eq_id))

                # Binary anomaly markers — single color, one legend entry
                if "is_alert" in grp.columns:
                    flagged = grp[grp["is_alert"]]
                    if not flagged.empty:
                        y_flag = y.loc[flagged.index]
                        lbl = (ANOMALY_LABEL if not anomaly_label_added
                               else "_nolegend_")
                        ax1.scatter(
                            flagged["timestamp"], y_flag,
                            color=ANOMALY_COLOR, marker="x", s=45,
                            linewidths=1.5, zorder=5, label=lbl)
                        anomaly_label_added = True

            for eq_id, grp in csv_scores.groupby("equipment_id"):
                grp = grp.sort_values("timestamp")
                color = color_map.get(str(eq_id), "#3498db")
                if "normalized_score" in grp.columns:
                    ax2.plot(grp["timestamp"], grp["normalized_score"],
                             color=color, linewidth=0.9, alpha=0.75)
                    if "is_alert" in grp.columns:
                        flagged = grp[grp["is_alert"]]
                        if not flagged.empty:
                            ax2.scatter(
                                flagged["timestamp"],
                                flagged["normalized_score"],
                                color=ANOMALY_COLOR, marker="o", s=22,
                                zorder=5)

            if "normalized_score" in csv_scores.columns and len(sensors) > 1:
                max_by_ts = (csv_scores.groupby("timestamp")["normalized_score"]
                             .max().sort_index())
                ax2.plot(max_by_ts.index, max_by_ts.values,
                         color="#2c3e50", linewidth=1.8,
                         label="CSV max score")

            ax2.axhline(self.threshold, color=ANOMALY_COLOR, linestyle="--",
                        linewidth=1.2,
                        label=f"threshold={self.threshold:.3f}")
            ax2.set_ylabel("anomaly score")
            ax2.set_ylim(0, 1.05)
            ax2.grid(alpha=0.3)

            if len(sensors) <= 10:
                ax1.legend(loc="upper right", fontsize=7, ncol=2)
            else:
                ax1.legend(loc="upper right", fontsize=7, ncol=3)
            ax2.legend(loc="lower right", fontsize=7)

            if "timestamp" in csv_scores.columns:
                t_min = csv_scores["timestamp"].min()
                t_max = csv_scores["timestamp"].max()
                self._set_time_axis(ax1, ax2, t_min, t_max)

            ax1.set_ylabel(ylabel)
            title = (f"Target CSV: {rec['display']}   |   "
                     f"{len(sensors)}/{len(all_sensors)} sensors checked, "
                     f"{n_alerts} anomalies, max score={rec['max_score']:.3f}")
            ax1.set_title(title, fontsize=10, loc="left", pad=8)

        else:
            # fallback: raw_data only (no scores CSV for this date)
            first = True
            ylabel = "value"
            for eq_id in sensors:
                df = self.raw_data.get(eq_id)
                if df is None or df.empty:
                    continue
                df = df.sort_values("timestamp")
                device, sensor = _split_eq(eq_id)
                vals = df["value"].astype(float)
                if len(sensors) > 1:
                    std = vals.std(ddof=0)
                    y = (vals - vals.mean()) / (std if std and std > 1e-12 else 1.0)
                    ylabel = "value (z-score per sensor)"
                else:
                    y = vals
                ax1.plot(df["timestamp"], y,
                         color=color_map.get(str(eq_id), "#3498db"),
                         linewidth=1.1, label=sensor or str(eq_id))
                first = False
            if first:
                ax1.text(0.5, 0.5, "No raw data",
                         transform=ax1.transAxes, ha="center", color="#888")
            else:
                ax1.legend(loc="upper right", fontsize=8)
            ax1.set_ylabel(ylabel)
            ax1.set_title(
                f"Target CSV: {rec['display']}   |   "
                f"{len(sensors)}/{len(all_sensors)} sensors checked "
                f"(no evaluation scores — click Scan with Auto-run on)",
                fontsize=10, loc="left", pad=8)

            ax2.text(0.5, 0.5,
                     "No evaluation scores for this date\n"
                     "(enable Auto-run detection and click Scan)",
                     ha="center", va="center", transform=ax2.transAxes,
                     color="#888", fontsize=10)
            ax2.axhline(self.threshold, color=ANOMALY_COLOR, linestyle="--",
                        linewidth=1.2, label=f"threshold={self.threshold:.3f}")
            ax2.set_ylabel("anomaly score")
            ax2.set_ylim(0, 1.05)
            ax2.legend(loc="lower right", fontsize=7)
            ax2.grid(alpha=0.3)

            t_min = t_max = None
            for eq_id in sensors:
                df = self.raw_data.get(eq_id)
                if df is not None and not df.empty and "timestamp" in df.columns:
                    ts = pd.to_datetime(df["timestamp"], errors="coerce",
                                        format="mixed")
                    t_min = ts.min() if t_min is None else min(t_min, ts.min())
                    t_max = ts.max() if t_max is None else max(t_max, ts.max())
            if t_min is not None and t_max is not None:
                self._set_time_axis(ax1, ax2, t_min, t_max)

        ax2.set_xlabel("time  (HH:MM)")
        ax1.grid(alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _set_time_axis(self, ax1, ax2, t_min, t_max):
        if t_min is None or t_max is None or pd.isna(t_min) or pd.isna(t_max):
            return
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

    # ── Alert table ──────────────────────────────────────────────────

    def _populate_alert_table(self, eq_ids):
        for item in self.alert_tree.get_children():
            self.alert_tree.delete(item)
        if self.alerts_df.empty or "equipment_id" not in self.alerts_df.columns:
            self.alert_title_var.set("Anomalies (0 — no anomalies on this date)")
            return

        eq_ids = set(str(x) for x in eq_ids)
        sub = self.alerts_df[
            self.alerts_df["equipment_id"].astype(str).isin(eq_ids)]
        self.alert_title_var.set(
            f"Anomalies for chosen CSV (showing top 200 of {len(sub)})")
        if sub.empty:
            return
        sort_col = ("confidence_score"
                    if "confidence_score" in sub.columns else None)
        if sort_col:
            sub = sub.sort_values(sort_col, ascending=False)
        for _, row in sub.head(200).iterrows():
            self.alert_tree.insert("", "end", values=(
                str(row.get("timestamp", "")),
                str(row.get("equipment_id", "")),
                f"{float(row.get('confidence_score', 0)):.3f}",
                row.get("severity_level", ""),
            ))

    # ── Utilities ────────────────────────────────────────────────────

    def _show_message(self, text):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, text, ha="center", va="center",
                transform=ax.transAxes, color="#888", fontsize=12)
        ax.axis("off")
        self.canvas.draw_idle()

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
