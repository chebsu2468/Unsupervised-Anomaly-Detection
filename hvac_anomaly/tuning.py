"""Core tuning methodology for Isolation Forest.

Iterates over normalization methods × contamination × IF hyperparameters,
evaluates each combo by F-beta on labeled validation rows, picks the
single best combo globally (one config for all sensors).

Also provides the label-CSV parsers (`build_labeled_df`) used by
`validation.py` and `evaluate_against_labels.py`.

NOTE on contamination: it only shifts sklearn's internal offset_ and has
zero effect on the min-max-normalized scores our pipeline consumes. All
contamination values will tie on F-beta. Included for completeness; drop
to ["auto"] in the search space to save compute.
"""
import itertools
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import fbeta_score

from .detection import AnomalyDetector, FEATURE_COLUMNS
from .ensemble import EnsembleManager
from .preprocessing import TimeSeriesPreprocessor
from .threshold import ThresholdManager

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class TuningConfig:

    isolation_forest_space: Dict[str, List] = field(default_factory=lambda: {
        "n_estimators": [100, 200],
        "contamination": ["auto", 0.05, 0.1],
        "max_samples": ["auto", 0.5],
        "max_features": [1.0],
    })

    normalization_methods: List[str] = field(
        default_factory=lambda: ["zscore", "minmax", "robust"]
    )

    max_fit_rows: int = 20_000
    calibration_quantile: float = 0.999
    fbeta_beta: float = 2.0

    n_point_anomalies: int = 20
    n_step_anomalies: int = 8
    n_drift_anomalies: int = 4
    synthetic_seed: int = 42

    random_state: int = 42


# ──────────────────────────────────────────────────────────────────────
# Label CSV handling (flat + structured formats)
# ──────────────────────────────────────────────────────────────────────

def _detect_label_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Detect (timestamp_col, label_col) from a labels CSV.

    Recognizes Chinese headers (記錄時間) and English headers (timestamp,
    Anomaly(Boolean), label, is_anomaly, ...).
    """
    ts_col = None
    label_col = None

    for c in df.columns:
        cl = str(c).strip().lower()
        if ts_col is None and cl in (
                "timestamp", "time", "datetime", "date_time",
                "記錄時間", "時間", "時間戳", "record_time"):
            ts_col = c
        if label_col is None and (
                "anomaly" in cl or cl in ("label", "is_anomaly", "target")):
            label_col = c

    if ts_col is None:
        # Fallback: first column that parses as datetime
        for c in df.columns:
            sample = pd.to_datetime(df[c], errors="coerce", format="mixed")
            if sample.notna().sum() >= max(1, len(df) // 2):
                ts_col = c
                break
    if ts_col is None:
        ts_col = df.columns[0]

    if label_col is None:
        raise ValueError(
            f"No label column found in labels CSV. "
            f"Columns: {list(df.columns)}. Expected a column whose name "
            f"contains 'anomaly' or is 'label'.")

    return ts_col, label_col


def _to_binary_label(series: pd.Series) -> np.ndarray:
    """Convert any boolean-ish label column to 0/1 ints."""
    if series.dtype == bool:
        return series.astype(int).values
    s = series.astype(str).str.strip().str.lower()
    return s.isin(("true", "1", "1.0", "yes", "t", "y", "是")).astype(int).values


def build_labeled_df(processed_df: pd.DataFrame,
                     labels_csv: pd.DataFrame) -> pd.DataFrame:
    """Join a labels CSV onto processed data.

    Two supported formats:

      Format A (structured):
          equipment_id,timestamp,label
          equipment_id must match ingestion output exactly.

      Format B (flat, with a sensor value column):
          記錄時間,大樓總空調負荷(Tons),Anomaly(Boolean)
          The middle column is a sensor name. We match it against
          processed_df['sensor'] and infer equipment_id. The value
          column is ignored — only timestamp + label matter.

    Returns processed_df joined with a 'label' column on
    (equipment_id, timestamp). Only matching rows survive.
    """
    if labels_csv is None or labels_csv.empty:
        return pd.DataFrame()

    ts_col, label_col = _detect_label_columns(labels_csv)

    labels = pd.DataFrame()
    labels["timestamp"] = pd.to_datetime(
        labels_csv[ts_col], errors="coerce", format="mixed")
    labels["label"] = _to_binary_label(labels_csv[label_col])

    # ── Determine equipment_id ─────────────────────────────────────
    if "equipment_id" in labels_csv.columns:
        labels["equipment_id"] = labels_csv["equipment_id"].astype(str)
    else:
        # Flat format — match the sensor column to processed_df['sensor']
        sensor_col = None
        available = None
        if "sensor" in processed_df.columns:
            available = set(
                processed_df["sensor"].astype(str).str.strip().unique())

        for c in labels_csv.columns:
            if c in (ts_col, label_col):
                continue
            c_stripped = str(c).strip()
            if available and c_stripped in available:
                sensor_col = c
                break

        if sensor_col is None:
            raise ValueError(
                "Could not identify the sensor column in the labels CSV.\n"
                f"  Labels columns: {list(labels_csv.columns)}\n"
                f"  Timestamp col detected: {ts_col!r}\n"
                f"  Label col detected:     {label_col!r}\n"
                f"  Available sensors (sample): "
                f"{sorted(available)[:8] if available else 'none'}")

        matches = processed_df[
            processed_df["sensor"].astype(str).str.strip()
            == str(sensor_col).strip()]
        if matches.empty:
            raise ValueError(
                f"Sensor column {sensor_col!r} not found in processed data.")

        unique_eq = matches["equipment_id"].astype(str).unique()
        if len(unique_eq) > 1:
            logger.warning(
                "Sensor %r appears in %d equipment_ids (%s...). Using %s.",
                sensor_col, len(unique_eq), list(unique_eq[:3]), unique_eq[0])
        labels["equipment_id"] = unique_eq[0]

    labels = labels.dropna(subset=["timestamp"])
    if labels.empty:
        return pd.DataFrame()

    # ── Join ───────────────────────────────────────────────────────
    p = processed_df.copy()
    p["timestamp"] = pd.to_datetime(p["timestamp"], errors="coerce",
                                     format="mixed")
    return p.merge(
        labels[["equipment_id", "timestamp", "label"]],
        on=["equipment_id", "timestamp"],
        how="inner",
    )


# ──────────────────────────────────────────────────────────────────────
# Synthetic anomaly injection (label-free proxy)
# ──────────────────────────────────────────────────────────────────────

def inject_synthetic_anomalies(df: pd.DataFrame, config: TuningConfig
                                ) -> Tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(config.synthetic_seed)
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    n = len(out)
    y = np.zeros(n, dtype=int)
    std = float(out["value"].std()) or 1.0

    if n >= 4:
        idx = rng.choice(n, size=min(config.n_point_anomalies, n // 4),
                         replace=False)
        out.loc[idx, "value"] += 6 * std
        y[idx] = 1

    for _ in range(config.n_step_anomalies):
        start = int(rng.integers(0, max(1, n - 12)))
        end = min(start + 12, n)
        out.loc[start:end, "value"] += 3 * std
        y[start:end] = 1

    for _ in range(config.n_drift_anomalies):
        start = int(rng.integers(0, max(1, n - 24)))
        end = min(start + 24, n)
        ramp = np.linspace(0, 5 * std, end - start)
        out.loc[start:end, "value"] += ramp
        y[start:end] = 1

    return out, y


# ──────────────────────────────────────────────────────────────────────
# Feature extraction helper
# ──────────────────────────────────────────────────────────────────────

def _extract_X(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    if cols:
        return df[cols].fillna(0).values
    if "value" in df.columns:
        return df[["value"]].fillna(0).values
    raise ValueError("No usable feature columns in data")


def _sweep_threshold(scores: np.ndarray, y: np.ndarray,
                     beta: float) -> Tuple[float, float, float, float]:
    """Sweep thresholds; return (best_fbeta, thr, precision, recall)."""
    if len(scores) == 0 or y.sum() == 0:
        return 0.0, 0.95, 0.0, 0.0
    lo = float(np.quantile(scores, 0.50))
    hi = float(np.quantile(scores, 0.9999))
    if hi - lo < 1e-9:
        return 0.0, float(hi), 0.0, 0.0
    beta2 = beta ** 2
    best = (0.0, float(hi), 0.0, 0.0)
    for thr in np.linspace(lo, hi, 100):
        pred = (scores >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        if tp + fn == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        denom = beta2 * precision + recall
        fb = ((1 + beta2) * precision * recall / denom) if denom > 0 else 0.0
        if fb > best[0]:
            best = (fb, float(thr), precision, recall)
    return best


# ──────────────────────────────────────────────────────────────────────
# Isolation Forest grid search (within a single normalization)
# ──────────────────────────────────────────────────────────────────────

def tune_isolation_forest(
    fit_df: pd.DataFrame,
    config: TuningConfig,
    labeled_df: Optional[pd.DataFrame] = None,
) -> Tuple[Dict, List[Dict]]:
    """Grid search IF hyperparams for a FIXED normalization."""
    if labeled_df is not None and "label" in labeled_df.columns:
        X_eval = _extract_X(labeled_df)
        y_eval = labeled_df["label"].astype(int).values
        mode = "supervised"
    else:
        anom_df, y_eval = inject_synthetic_anomalies(fit_df, config)
        anom_proc = TimeSeriesPreprocessor().preprocess(anom_df)
        X_eval = _extract_X(anom_proc)
        mode = "synthetic"

    X_fit = _extract_X(fit_df)
    if len(X_fit) == 0 or len(X_eval) == 0:
        logger.warning("tune_isolation_forest: empty fit or eval data")
        return {}, []

    space = config.isolation_forest_space
    keys = list(space.keys())
    history: List[Dict] = []
    best_params: Optional[Dict] = None
    best_score = -1.0

    for combo in itertools.product(*(space[k] for k in keys)):
        params = dict(zip(keys, combo))
        try:
            model = IsolationForest(random_state=config.random_state, **params)
            model.fit(X_fit)
            scores = -model.decision_function(X_eval)
            fbeta, thr, prec, rec = _sweep_threshold(
                scores, y_eval, beta=config.fbeta_beta)
            history.append({"params": params, "fbeta": fbeta, "mode": mode})
            if fbeta > best_score:
                best_score, best_params = fbeta, params
        except Exception as exc:
            logger.warning("IF grid search failed for %s: %s", params, exc)
            history.append({"params": params, "fbeta": -1.0,
                            "error": str(exc), "mode": mode})

    return best_params or {}, history


# ──────────────────────────────────────────────────────────────────────
# Threshold calibration
# ──────────────────────────────────────────────────────────────────────

def calibrate_threshold(
    scores: np.ndarray,
    labels: Optional[np.ndarray] = None,
    quantile: float = 0.999,
    beta: float = 2.0,
) -> float:
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return 0.95
    if labels is not None:
        y = np.asarray(labels, dtype=int)
        if y.sum() > 0:
            fb, thr, _, _ = _sweep_threshold(scores, y, beta=beta)
            if fb > 0:
                return thr
    return float(np.quantile(scores, quantile))


# ──────────────────────────────────────────────────────────────────────
# Full fit: iterate normalizations, pick winner, fit + calibrate
# ──────────────────────────────────────────────────────────────────────

def fit_pipeline(
    training_df: pd.DataFrame,
    preprocessor: TimeSeriesPreprocessor,
    config: TuningConfig,
    algorithms: List[str],
    labeled_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """Iterate over normalization methods. For each:
      1. Re-preprocess training_df with that normalization
      2. Re-join label keys
      3. Tune + fit IF on that normalization's features
      4. Score labeled rows, compute F-beta
    Pick the single best normalization (global — one config for all sensors).
    """
    # Extract label keys (equipment_id, timestamp, label) for re-join
    label_keys = None
    if labeled_df is not None and not labeled_df.empty:
        needed = ("equipment_id", "timestamp", "label")
        if all(c in labeled_df.columns for c in needed):
            lk = labeled_df[list(needed)].copy()
            lk["equipment_id"] = lk["equipment_id"].astype(str)
            lk["timestamp"] = pd.to_datetime(lk["timestamp"],
                                             errors="coerce", format="mixed")
            lk = lk.dropna(subset=["timestamp"])
            label_keys = lk
            print(f"[tuning] extracted {len(label_keys)} label keys for re-join")

    norm_methods = list(getattr(config, "normalization_methods", None)
                        or ["zscore"])
    if not norm_methods:
        norm_methods = ["zscore"]

    best_overall = None
    norm_history: List[Dict] = []

    for norm in norm_methods:
        print(f"\n[tuning] === normalization: {norm} ===")

        fresh_pre = TimeSeriesPreprocessor(
            interpolation_method=preprocessor.interpolation_method,
            rolling_window=preprocessor.rolling_window,
            normalization=norm,
        )
        processed = fresh_pre.preprocess(training_df)

        # Re-join labels onto freshly processed data
        re_labeled = None
        if label_keys is not None and not label_keys.empty:
            p_join = processed.copy()
            p_join["equipment_id"] = p_join["equipment_id"].astype(str)
            p_join["timestamp"] = pd.to_datetime(p_join["timestamp"],
                                                 errors="coerce", format="mixed")
            re_labeled = p_join.merge(
                label_keys, on=["equipment_id", "timestamp"], how="inner"
            ).drop_duplicates(subset=["equipment_id", "timestamp"], keep="last")

        if re_labeled is None or re_labeled.empty:
            print(f"[tuning] norm={norm}: no labeled rows after re-join")
            norm_history.append({"normalization": norm,
                                 "status": "no_labeled_rows"})
            continue

        n_anom = int((re_labeled["label"] == 1).sum())
        n_norm = int((re_labeled["label"] == 0).sum())
        print(f"[tuning] norm={norm}: re-joined {len(re_labeled)} labeled rows "
              f"({n_anom} anomaly, {n_norm} normal)")

        if n_anom == 0:
            norm_history.append({"normalization": norm,
                                 "status": "no_anomalies"})
            continue

        # Fit set: exclude labeled anomalies
        proc_eq_ts = (
            processed["equipment_id"].astype(str) + "::"
            + pd.to_datetime(processed["timestamp"], errors="coerce",
                             format="mixed").dt.strftime("%Y-%m-%d %H:%M:%S")
        )
        anom_rows = re_labeled[re_labeled["label"] == 1]
        anom_eq_ts = set(
            anom_rows["equipment_id"].astype(str) + "::"
            + pd.to_datetime(anom_rows["timestamp"], errors="coerce",
                             format="mixed").dt.strftime("%Y-%m-%d %H:%M:%S")
        )
        fit_df = processed[~proc_eq_ts.isin(anom_eq_ts)].copy()

        if len(fit_df) < 50:
            print(f"[tuning] norm={norm}: too few fit rows ({len(fit_df)})")
            norm_history.append({"normalization": norm,
                                 "status": "too_few_fit_rows"})
            continue

        # Subsample for fit
        max_fit = config.max_fit_rows
        if len(fit_df) > max_fit:
            fit_df_sample = fit_df.sample(max_fit,
                                          random_state=config.random_state)
        else:
            fit_df_sample = fit_df

        # Tune IF on this normalization's features
        best_if_params: Dict = {}
        if_history: List[Dict] = []
        if "isolation_forest" in algorithms:
            best_if_params, if_history = tune_isolation_forest(
                fit_df_sample, config, labeled_df=re_labeled)
            print(f"[tuning] norm={norm}: best IF params = {best_if_params}")

        # Fit all detectors
        detectors: Dict[str, AnomalyDetector] = {}
        for algo in algorithms:
            try:
                if algo == "isolation_forest":
                    det = AnomalyDetector("isolation_forest", **best_if_params)
                else:
                    det = AnomalyDetector(algo)
                det.fit(fit_df_sample)
                detectors[algo] = det
            except Exception as exc:
                print(f"[warn] {algo} fit failed (norm={norm}): {exc}")

        if not detectors:
            norm_history.append({"normalization": norm,
                                 "status": "no_detectors"})
            continue

        ensemble = EnsembleManager(detectors)

        # Score labeled rows with fitted ensemble
        individual = {}
        for name, det in detectors.items():
            try:
                individual[name] = det.detect(re_labeled)["normalized_score"]
            except Exception as exc:
                print(f"[warn] detector {name} failed on labeled: {exc}")
        if not individual:
            norm_history.append({"normalization": norm,
                                 "status": "no_scores"})
            continue

        combined = ensemble.combine_scores(individual)
        y_true = re_labeled["label"].astype(int).values
        y_score = combined.values.astype(float)

        beta = config.fbeta_beta
        best_fb, best_thr, precision, recall = _sweep_threshold(
            y_score, y_true, beta=beta)

        if best_fb == 0.0:
            best_thr = float(np.quantile(y_score, config.calibration_quantile))

        print(f"[tuning] norm={norm}: F{beta:g}={best_fb:.4f} "
              f"P={precision:.3f} R={recall:.3f} thr={best_thr:.4f}")

        norm_history.append({
            "normalization": norm,
            "best_if_params": best_if_params,
            "fbeta": best_fb,
            "precision": precision,
            "recall": recall,
            "threshold": best_thr,
        })

        if best_overall is None or best_fb > best_overall["fbeta"]:
            best_overall = {
                "normalization": norm,
                "best_if_params": best_if_params,
                "fbeta": best_fb,
                "threshold": best_thr,
                "precision": precision,
                "recall": recall,
                "detectors": detectors,
                "ensemble": ensemble,
                "preprocessor": fresh_pre,
                "if_history": if_history,
                "processed_df": processed,
            }

    if best_overall is None:
        raise RuntimeError(
            "No normalization candidate produced a valid model. "
            "Check that labels join correctly and both classes are present.")

    print(f"\n[tuning] ★★ WINNER: normalization={best_overall['normalization']}, "
          f"F{config.fbeta_beta:g}={best_overall['fbeta']:.4f}, "
          f"thr={best_overall['threshold']:.4f}")

    threshold_mgr = ThresholdManager()
    threshold_mgr.type_thresholds["ensemble"] = best_overall["threshold"]

    tuning_info = {
        "best_if_params": best_overall["best_if_params"],
        "if_history": best_overall.get("if_history", []),
        "threshold": best_overall["threshold"],
        "n_detectors": len(best_overall["detectors"]),
        "fit_mode": ("exclude_labeled_anomalies"
                     if labeled_df is not None else "all_training"),
        "labeled_mode": labeled_df is not None,
        "best_normalization": best_overall["normalization"],
        "normalization_history": norm_history,
        "fbeta": best_overall["fbeta"],
        "precision": best_overall["precision"],
        "recall": best_overall["recall"],
    }

    return {
        "detectors": best_overall["detectors"],
        "ensemble": best_overall["ensemble"],
        "threshold_mgr": threshold_mgr,
        "tuning_info": tuning_info,
        "preprocessor": best_overall["preprocessor"],
        "processed_df": best_overall.get("processed_df"),
    }
