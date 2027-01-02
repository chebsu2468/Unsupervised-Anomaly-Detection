#!/usr/bin/env python
"""plot_alerts_gui.py — desktop viewer: Date → Target CSV → Chart.

REAL-TIME SCORING:
  - No disk writes of scores/alerts
  - Pipeline cached per model — loaded once per model, reused
  - CSV index cached on engine — rglob walk only happens once
  - Date switch = ingest + preprocess + score → in-memory DataFrames

Previous slow path (write scores CSV → read back) removed.
"""
import argparse
import json
import pickle
import re
import threading
import time
import traceback
from collections import defaultdict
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
    "Arial Unicode MS", "Microsoft JhengHei", "Microsoft YaHei",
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
            print("[font] WARNING: no CJK font found", flush=True)
    except Exception as exc:
        print(f"[font] check failed: {exc}", flush=True)


_check_cjk_fonts()

CHECKED = "☑"
UNCHECKED = "☐"

ANOMALY_COLOR = "#e74c3c"
ANOMALY_LABEL = "anomaly"
LABEL_ANOMALY = "anomaly"
LABEL_NONE = "none"

FOLDER_PREFIX = "__folder__"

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


def _inspect_model_file(path: Path) -> dict:
    info = {
        "name": path.name, "path": str(path),
        "train_date": "", "validated": False,
        "threshold": None, "n_detectors": None,
    }
    try:
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        info["train_date"] = str(payload.get("train_date", "") or "")
        ti = payload.get("tuning_info", {}) or {}
        info["validated"] = bool(ti.get("labeled_mode", False))
        info["threshold"] = ti.get("threshold")
        info["n_detectors"] = len(payload.get("detectors", {}) or {})
    except Exception:
        pass
    return info


class AlertViewer:
    def __init__(self, engine: DataIngestionEngine,
                 alerts_dir: str, threshold: float = 0.95,
                 initial_date: str = None,
                 model_dir: str = None):
        self.engine = engine
        self.alerts_dir = Path(alerts_dir)
        self.threshold = float(threshold)
        if model_dir:
            self.model_dir = Path(model_dir)
        else:
            self.model_dir = Path(alerts_dir).resolve().parent / "models"
        self.models = []
        self.model_map = {}

        # ← NEW: pipeline cache — one loaded pipeline per model file
        self._pipeline_cache = {}

        self.alerts_df = pd.DataFrame()
        self.scores_df = pd.DataFrame()
        self.raw_data = {}
        self.meta = {}
        self.entries = []
        self.entry_map = {}
        self._scanning = False
        self.current_date = None

        self.selected_csv_key = None
        self.csv_info = {}
        self.checked_sensors = set()

        self.pending_nav = None
        self._suppress_csv_select = False

        self._build_ui()
        self._refresh_date_combo()
        self._refresh_models()

        # ← NEW: warm up CSV index cache (one-time rglob)
        t0 = time.time()
        try:
            self.engine._all_csv_files()
            n = len(getattr(self.engine, "_csv_cache", []) or [])
            print(f"[init] CSV index cached: {n:,} files in "
                  f"{time.time()-t0:.1f}s", flush=True)
        except Exception as exc:
            print(f"[warn] CSV index warm-up failed: {exc}", flush=True)

        if initial_date:
            resolved = self._resolve_date(initial_date)
            self.date_var.set(resolved or initial_date)
        elif self.entries:
            self.date_var.set(self.entries[0]["display"])

        print(f"[init] {len(self.entries)} folder entries discovered", flush=True)
        print(f"[init] categories: {self.engine.categories}", flush=True)
        print(f"[init] {len(self.models)} model file(s) discovered in "
              f"{self.model_dir}", flush=True)
        if self.date_var.get():
            self.root.after(200, self._scan_current_date)
        else:
            self.status_var.set(
                "No folders under CSV_Output/. Check the path.")

    # ── pipeline cache (NEW) ─────────────────────────────────────────

    def _get_pipeline(self, model_file):
        """Load (or return cached) pipeline for the given model file."""
        key = model_file or "__default__"
        if key in self._pipeline_cache:
            return self._pipeline_cache[key]

        print(f"[model] loading pipeline for "
              f"{model_file or 'default'} ...", flush=True)
        p = scan_date.get_pipeline(
            source_dir=str(Path(self.engine.base_path).resolve()),
            output_dir=str(self.alerts_dir.resolve()),
            model_dir=str(self.model_dir.resolve()),
            model_file=model_file,
            verbose=True,
        )
        # Share the pre-warmed CSV index cache
        try:
            if getattr(self.engine, "_csv_cache", None) is not None:
                p.ingestion._csv_cache = self.engine._csv_cache
        except Exception:
            pass
        self._pipeline_cache[key] = p
        return p

    # ── UI ───────────────────────────────────────────────────────────

    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title(
            "HVAC Anomaly Viewer — Date → Target CSV → Chart (real-time)")
        self.root.geometry("1520x980")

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

        self.prev_date_btn = ttk.Button(
            top, text="◀ Prev date",
            command=lambda: self._navigate_date(-1))
        self.prev_date_btn.pack(side="left", padx=1)
        self.next_date_btn = ttk.Button(
            top, text="Next date ▶",
            command=lambda: self._navigate_date(1))
        self.next_date_btn.pack(side="left", padx=(1, 8))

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

        model_bar = ttk.Frame(self.root)
        model_bar.pack(fill="x", padx=8, pady=(0, 4))

        ttk.Label(model_bar, text="Model:").pack(side="left")
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(
            model_bar, textvariable=self.model_var, width=56, state="readonly")
        self.model_combo.pack(side="left", padx=4)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)

        ttk.Button(model_bar, text="Refresh models",
                   command=self._refresh_models).pack(side="left", padx=(0, 8))

        self.model_info_var = tk.StringVar(value="")
        ttk.Label(model_bar, textvariable=self.model_info_var,
                  foreground="#7f8c8d").pack(side="left", padx=6)

        main_pane = ttk.PanedWindow(self.root, orient="horizontal")
        main_pane.pack(fill="both", expand=True, padx=8, pady=4)

        left_pane = ttk.PanedWindow(main_pane, orient="vertical")
        main_pane.add(left_pane, weight=1)

        csv_frame = ttk.Frame(left_pane)
        left_pane.add(csv_frame, weight=2)
        ttk.Label(csv_frame,
                  text="2. Target CSV (grouped by folder)").pack(anchor="w")

        self.csv_tree = ttk.Treeview(
            csv_frame,
            columns=("n_sensors", "n_alerts", "max_score"),
            show="tree headings", height=14)
        self.csv_tree.heading("#0", text="Folder / CSV")
        self.csv_tree.heading("n_sensors", text="Cols")
        self.csv_tree.heading("n_alerts", text="Anomalies")
        self.csv_tree.heading("max_score", text="Max")
        self.csv_tree.column("#0", width=210)
        self.csv_tree.column("n_sensors", width=42, anchor="e")
        self.csv_tree.column("n_alerts", width=60, anchor="e")
        self.csv_tree.column("max_score", width=52, anchor="e")
        self.csv_tree.pack(fill="both", expand=True)
        self.csv_tree.bind("<<TreeviewSelect>>", self._on_csv_select)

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

        right = ttk.Frame(main_pane)
        main_pane.add(right, weight=3)

        self.figure = Figure(figsize=(10, 6.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right)
        self.toolbar.update()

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

    # ── model discovery ──────────────────────────────────────────────

    def _refresh_models(self):
        self.models = []
        self.model_map = {}
        if self.model_dir.exists():
            for p in sorted(self.model_dir.glob("*.pkl")):
                info = _inspect_model_file(p)
                self.models.append(info)

        self.models.sort(
            key=lambda m: (0 if m["validated"] else 1,
                           m["train_date"] or "",
                           m["name"]),
        )

        displays = ["(auto / default)"]
        self.model_map["(auto / default)"] = None

        for m in self.models:
            tag = "validated" if m["validated"] else "trained"
            parts = [m["name"], f"[{tag}]"]
            if m["train_date"]:
                parts.append(f"date={m['train_date']}")
            if m["threshold"] is not None:
                try:
                    parts.append(f"thr={float(m['threshold']):.3f}")
                except Exception:
                    pass
            display = "  ".join(parts)
            displays.append(display)
            self.model_map[display] = m["name"]

        self.model_combo["values"] = displays
        if self.model_var.get() not in displays:
            validated = [d for d in displays[1:] if "[validated]" in d]
            if validated:
                self.model_var.set(validated[-1])
            else:
                self.model_var.set("(auto / default)")

        self._update_model_info_label()
        print(f"[models] {len(self.models)} model(s) found in {self.model_dir}",
              flush=True)

    def _selected_model_filename(self):
        disp = (self.model_var.get() or "").strip()
        return self.model_map.get(disp)

    def _update_model_info_label(self):
        fname = self._selected_model_filename()
        if not fname:
            self.model_info_var.set("using default models/hvac_models.pkl")
            return
        for m in self.models:
            if m["name"] == fname:
                bits = ["validated" if m["validated"] else "trained"]
                if m["train_date"]:
                    bits.append(f"date={m['train_date']}")
                if m["threshold"] is not None:
                    try:
                        bits.append(f"thr={float(m['threshold']):.3f}")
                    except Exception:
                        pass
                self.model_info_var.set("  ·  ".join(bits))
                return
        self.model_info_var.set(fname)

    def _on_model_selected(self, event=None):
        self._update_model_info_label()
        fname = self._selected_model_filename()
        print(f"[model-select] {fname or '(auto / default)'}", flush=True)
        text = self.date_var.get().strip()
        if self._resolve_date(text):
            self._scan_current_date()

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

    # ── date navigation ──────────────────────────────────────────────

    def _available_dates(self):
        dates = set()
        for e in self.entries:
            if e.get("category") and e.get("date"):
                dates.add(e["date"])
        return sorted(dates)

    def _first_csv_item(self):
        for folder_id in self.csv_tree.get_children():
            children = self.csv_tree.get_children(folder_id)
            if children:
                return children[0]
        return None

    def _navigate_date(self, direction: int):
        if self._scanning:
            self.status_var.set("Scan in progress — please wait")
            return
        if not self.current_date:
            self.status_var.set("Scan a date first")
            return

        date_list = self._available_dates()
        if not date_list:
            self.status_var.set("No dates available")
            return

        try:
            current_idx = date_list.index(self.current_date)
        except ValueError:
            self.status_var.set(
                f"Current date {self.current_date} not in available list")
            return

        target_idx = current_idx + direction
        if target_idx < 0 or target_idx >= len(date_list):
            self.status_var.set(
                f"No {'next' if direction > 0 else 'previous'} date "
                f"(at {'end' if target_idx >= len(date_list) else 'start'} "
                f"of {len(date_list)} date(s))")
            return

        target_date = date_list[target_idx]

        pending = None
        if self.selected_csv_key:
            pending = {
                "csv_key": self.selected_csv_key,
                "sensors": set(self.checked_sensors),
            }

        print(f"[nav] {direction:+d}: {self.current_date} → {target_date}  "
              f"csv={self.selected_csv_key or '(none)'}  "
              f"sensors={len(self.checked_sensors)}", flush=True)

        self.date_var.set(target_date)
        self._scan_current_date(pending_nav=pending)

    def _apply_pending_nav(self, csv_key: str, sensors: set):
        """After scan, restore CSV + sensors if possible. Direct plot."""
        rec = self.csv_info.get(csv_key)
        if rec is None:
            print(f"[nav] csv not in csv_info: {csv_key}", flush=True)
            self._select_first_csv()  # ← fallback: pick first CSV
            return

        self._suppress_csv_select = True
        try:
            if self.csv_tree.exists(csv_key):
                self.csv_tree.selection_set(csv_key)
                self.csv_tree.focus(csv_key)
                self.csv_tree.see(csv_key)
        except Exception as exc:
            print(f"[nav] tree selection failed: {exc}", flush=True)
        finally:
            self._suppress_csv_select = False

        self.selected_csv_key = csv_key

        available = {str(x) for x in rec["sensors"]}
        valid_sensors = sensors.intersection(available)
        if not valid_sensors and available:
            sorted_avail = sorted(available)
            valid_sensors = {sorted_avail[0]}
            print(f"[nav] sensors not found — using first: "
                  f"{sorted_avail[0]}", flush=True)

        self.checked_sensors = valid_sensors
        self._refresh_sensor_list(rec)
        self._plot_csv(csv_key)  # ← direct plot, no event dependency
        self._populate_alert_table(rec["sensors"])
        print(f"[nav] applied: csv={csv_key}  sensors={len(valid_sensors)}",
              flush=True)

    # ── enrichment helper ────────────────────────────────────────────

    def _add_csv_keys(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add csv_key + csv_display to a scores/alerts DataFrame."""
        if df is None or df.empty:
            return df
        df = df.copy()
        if "csv_key" not in df.columns:
            cat = df["category"].astype(str).fillna("")
            dev = df["device"].astype(str).fillna("")
            df["csv_key"] = cat + "::" + dev
        if "csv_display" not in df.columns:
            cat = df["category"].astype(str).fillna("")
            dev = df["device"].astype(str).fillna("")
            df["csv_display"] = np.where(
                cat.str.len() > 0,
                cat + "/" + dev + ".csv",
                dev + ".csv",
            )
        if "is_alert" in df.columns and df["is_alert"].dtype != bool:
            df["is_alert"] = df["is_alert"].astype(str).str.lower().isin(
                ("true", "1", "1.0"))
        return df

    # ── scan (NEW real-time path) ────────────────────────────────────

    def _scan_current_date(self, pending_nav=None):
        if self._scanning:
            return
        text = self.date_var.get().strip()
        date = self._resolve_date(text)
        if not date:
            self.status_var.set(f"Invalid date/folder: '{text}'")
            return

        self.pending_nav = pending_nav

        self._scanning = True
        self.scan_btn.config(state="disabled")
        model_fname = self._selected_model_filename()
        self.status_var.set(
            f"Scoring {date}..." +
            (f"  [{model_fname}]" if model_fname else ""))
        print(f"[scan] start: {date}  model={model_fname or 'default'}  "
              f"nav={pending_nav is not None}", flush=True)

        threading.Thread(
            target=self._do_scan, args=(date,), daemon=True).start()

    def _do_scan(self, date):
        """Score date IN MEMORY using cached pipeline. No disk writes."""
        try:
            model_fname = self._selected_model_filename()
            p = self._get_pipeline(model_fname)

            t0 = time.time()
            alerts_list, scores_df, threshold, n_sensors = \
                p.score_date(date)
            elapsed = time.time() - t0

            # Build alerts_df from scores_df (fast — no DataFrame-from-list)
            if not scores_df.empty:
                scores_df = self._add_csv_keys(scores_df)
                is_alert_mask = scores_df.get(
                    "is_alert", pd.Series(False, index=scores_df.index))
                alerts_df = scores_df[is_alert_mask].copy()
                alerts_df["confidence_score"] = alerts_df["normalized_score"]
                alerts_df["severity_level"] = np.where(
                    alerts_df["normalized_score"] > 0.95,
                    "high", "medium")
            else:
                alerts_df = pd.DataFrame()

            meta = {
                "date": date,
                "threshold": threshold,
                "n_sensors": n_sensors,
                "n_alerts": len(alerts_df),
                "n_scored_rows": len(scores_df),
                "elapsed_s": elapsed,
            }

            print(f"[scan] done: {date}  alerts={len(alerts_df)}  "
                  f"scores={len(scores_df)}  thr={threshold:.4f}  "
                  f"({elapsed:.1f}s)", flush=True)

            self.root.after(0, self._scan_done,
                            date, alerts_df, {}, scores_df, meta, None)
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
            self.pending_nav = None
            return

        self.current_date = date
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
            n_csv = sum(len(self.csv_tree.get_children(f))
                        for f in self.csv_tree.get_children())
            n_sensors = self._count_sensors()
            n_alerts = len(self.alerts_df)
            model_fname = self._selected_model_filename() or "default"
            elapsed = self.meta.get("elapsed_s", 0.0)
            self.status_var.set(
                f"{date}: {n_alerts} anomalies · {n_csv} CSVs · "
                f"{n_sensors} sensors · thr={self.threshold:.3f} · "
                f"model={model_fname} · {elapsed:.1f}s")

            # ── Selection logic ────────────────────────────────────
            if self.pending_nav:
                pending = self.pending_nav
                self.pending_nav = None
                pending_csv = pending["csv_key"]
                pending_sensors = pending["sensors"]

                if self.csv_tree.exists(pending_csv):
                    self._apply_pending_nav(pending_csv, pending_sensors)
                else:
                    # Pending CSV not on this date → select first CSV
                    self._select_first_csv()
            else:
                self._select_first_csv()

            # ── Safety net: force-redraw chart ─────────────────────
            # Runs unconditionally at the end — catches any case where
            # selection/plotting above failed silently.
            self._force_redraw()

            print(f"[scan] ui ready: {n_csv} CSVs, {n_sensors} sensors",
                  flush=True)
        except Exception as exc:
            print(f"[scan_done] ui error: {exc}", flush=True)
            traceback.print_exc()
            # Last-resort fallback
            try:
                self._show_message(f"Chart refresh error:\n{exc}")
            except Exception:
                pass

    def _select_first_csv(self):
        """Programmatically select the first CSV and directly plot it.

        Does NOT rely on <<TreeviewSelect>> firing — plots explicitly
        so the chart always updates.
        """
        first_csv = self._first_csv_item()
        if not first_csv:
            self._show_message(
                f"No CSV data for {self.current_date}.\n"
                f"Check filters (min score / search) or CSV_Output/.")
            return

        # Sync tree selection (visual)
        self._suppress_csv_select = True
        try:
            self.csv_tree.selection_set(first_csv)
            self.csv_tree.focus(first_csv)
            self.csv_tree.see(first_csv)
        except Exception as exc:
            print(f"[select] tree selection failed: {exc}", flush=True)
        finally:
            self._suppress_csv_select = False

        rec = self.csv_info.get(first_csv)
        if rec is None:
            print(f"[select] csv_info missing for: {first_csv}", flush=True)
            self._show_message(f"CSV data not found: {first_csv}")
            return

        # Reset checked_sensors to first available sensor
        self.selected_csv_key = first_csv
        sorted_sensors = sorted(str(x) for x in rec["sensors"])
        self.checked_sensors = {sorted_sensors[0]} if sorted_sensors else set()

        # Update all panels — direct calls, no event dependency
        self._refresh_sensor_list(rec)
        self._plot_csv(first_csv)          # ← CHART REFRESH
        self._populate_alert_table(rec["sensors"])

    def _force_redraw(self):
        """Final safety-net redraw. Called at the very end of _scan_done."""
        if self.selected_csv_key and self.selected_csv_key in self.csv_info:
            try:
                self._plot_csv(self.selected_csv_key)
            except Exception as exc:
                print(f"[redraw] plot failed for "
                      f"{self.selected_csv_key}: {exc}", flush=True)
                traceback.print_exc()
                self._show_message(f"Chart error: {exc}")
        elif not self.csv_info:
            self._show_message(
                f"No CSV data for {self.current_date}.\n"
                f"Check filters (min score / search) or CSV_Output/.")
        else:
            self._show_message(
                "No CSV selected.\nClick a CSV in the folder tree.")

    def _redraw_current(self):
        """Manual redraw — hooked to the Redraw button."""
        if self.selected_csv_key and self.selected_csv_key in self.csv_info:
            rec = self.csv_info[self.selected_csv_key]
            self._refresh_sensor_list(rec)
            self._plot_csv(self.selected_csv_key)
            self._populate_alert_table(rec["sensors"])
            self.status_var.set(
                f"Redrew: {self.selected_csv_key} "
                f"({len(self.checked_sensors)} sensors)")
        else:
            self._show_message("No CSV selected")
            self.status_var.set("No CSV selected to redraw")

    def _count_sensors(self):
        if not self.scores_df.empty and "equipment_id" in self.scores_df.columns:
            return self.scores_df["equipment_id"].nunique()
        return len(self.raw_data)

    # ── CSV list (folder-grouped) ────────────────────────────────────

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
                display = f"{device}.csv"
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
                display = f"{device}.csv"
                rec = ensure(csv_key, display, cat, device)
                rec["sensors"].add(str(eq_id))
                rec["n_rows"] += (len(df) if df is not None else 0)

        if not self.alerts_df.empty and "equipment_id" in self.alerts_df.columns:
            for _, row in self.alerts_df.iterrows():
                eq_id = str(row["equipment_id"])
                device, sensor = _split_eq(eq_id)
                cat = str(row.get("category", "") or "")
                csv_key = f"{cat}::{device}"
                display = f"{device}.csv"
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

        groups = defaultdict(list)
        for rec in rows:
            cat = rec.get("category") or "OTHER"
            groups[cat].append(rec)

        for cat in sorted(groups, key=lambda c: c.lower()):
            folder_id = f"{FOLDER_PREFIX}{cat}"
            cat_recs = groups[cat]
            total_sensors = sum(len(r["sensors"]) for r in cat_recs)
            total_alerts = sum(r["n_alerts"] for r in cat_recs)
            max_score = max((r["max_score"] for r in cat_recs), default=0.0)

            self.csv_tree.insert(
                "", "end", iid=folder_id,
                text=f"📁 {cat}",
                values=(total_sensors, total_alerts,
                        f"{max_score:.3f}"),
                open=True,
            )

            for rec in sorted(cat_recs,
                              key=lambda r: (-r["n_alerts"],
                                             r["display"].lower())):
                self.csv_tree.insert(
                    folder_id, "end", iid=rec["csv_key"],
                    text=rec["display"][:32],
                    values=(len(rec["sensors"]), rec["n_alerts"],
                            f"{rec['max_score']:.3f}"),
                )

    def _apply_filters(self):
        self._refresh_csv_list()
        if self.selected_csv_key and self.csv_tree.exists(self.selected_csv_key):
            self.csv_tree.selection_set(self.selected_csv_key)
            self.csv_tree.see(self.selected_csv_key)
            self._on_csv_select(None)
        else:
            first_csv = self._first_csv_item()
            if first_csv:
                self.csv_tree.selection_set(first_csv)
                self.csv_tree.focus(first_csv)
                self._on_csv_select(None)

    # ── CSV selection ────────────────────────────────────────────────

    def _on_csv_select(self, event):
        if getattr(self, "_suppress_csv_select", False):
            return

        sel = self.csv_tree.selection()
        if not sel:
            # Nothing selected — but don't leave a stale chart if we have a key
            if self.selected_csv_key and self.selected_csv_key in self.csv_info:
                self._plot_csv(self.selected_csv_key)
            return
        csv_key = str(sel[0])

        if csv_key.startswith(FOLDER_PREFIX):
            try:
                is_open = self.csv_tree.item(csv_key, "open")
                self.csv_tree.item(csv_key, open=not is_open)
            except Exception:
                pass
            return

        new_csv = (csv_key != self.selected_csv_key)
        self.selected_csv_key = csv_key
        rec = self.csv_info.get(csv_key)
        if rec is None:
            print(f"[csv-select] rec missing for {csv_key}", flush=True)
            return

        try:
            if new_csv:
                sorted_sensors = sorted(str(x) for x in rec["sensors"])
                self.checked_sensors = (
                    {sorted_sensors[0]} if sorted_sensors else set()
                )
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

    # ── Data access ──────────────────────────────────────────────────

    def _scores_for_csv(self, csv_key):
        if self.scores_df.empty or "csv_key" not in self.scores_df.columns:
            return pd.DataFrame()
        return self.scores_df[self.scores_df["csv_key"] == csv_key].copy()

    def _alerts_for_csv(self, csv_key):
        if self.alerts_df.empty or "csv_key" not in self.alerts_df.columns:
            return pd.DataFrame()
        return self.alerts_df[self.alerts_df["csv_key"] == csv_key].copy()

    # ── Plot ─────────────────────────────────────────────────────────

    def _plot_csv(self, csv_key):
        rec = self.csv_info.get(csv_key)
        if rec is None:
            print(f"[plot] rec not found for csv_key={csv_key!r}; "
                  f"csv_info has {len(self.csv_info)} keys", flush=True)
            self._show_message(f"CSV not found: {csv_key}")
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
            cat_prefix = f"{rec['category']}/" if rec.get("category") else ""
            title = (f"Target CSV: {cat_prefix}{rec['display']}   |   "
                     f"{len(sensors)}/{len(all_sensors)} sensors checked, "
                     f"{n_alerts} anomalies, max score={rec['max_score']:.3f}")
            ax1.set_title(title, fontsize=10, loc="left", pad=8)

        else:
            self._show_message("No scores available for this CSV")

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
    ap.add_argument("--model-dir", default=None)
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
        model_dir=args.model_dir,
    )
    viewer.run()


if __name__ == "__main__":
    main()
