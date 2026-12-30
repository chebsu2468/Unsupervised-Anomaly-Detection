"""Core tuning methodology for Isolation Forest.

Owns:
  - hyperparameter search spaces
  - synthetic anomaly injection (label-free tuning)
  - supervised tuning when labeled data is provided
  - F-beta threshold calibration (FN-averse)
  - fit_pipeline: single entry point that fits detectors, ensemble, threshold

This module has NO dependency on CLI or UI. Only numpy / pandas / sklearn.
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
    """Hyperparameter search space + fitting parameters.

    Isolation Forest: tuned by grid search (label-free or labeled).
    Other algorithms: fitted with their defaults (no tuning).
    """

    # Isolation Forest search space
    # n_estimators × max_samples × max_features = 3 × 3 × 2 = 18 combos
    # Note: contamination does NOT affect decision_function scores, so we
    # don't tune it — threshold calibration handles the boundary.
    isolation_forest_space: Dict[str, List] = field(default_factory=lambda: {
        "n_estimators": [100, 200, 300],
        "max_samples": ["auto", 0.3, 0.5],
        "max_features": [1.0, 0.8],
    })

    # Training / calibration
    max_fit_rows: int = 20_000
    calibration_quantile: float = 0.999   # used when no labels
    fbeta_beta: float = 2.0               # FN-averse (recall weighted 4×)

    # Synthetic anomaly injection (used when no labels)
    n_point_anomalies: int = 20
    n_step_anomalies: int = 8
    n_drift_anomalies: int = 4
    synthetic_seed: int = 42

    random_state: int = 42


# ──────────────────────────────────────────────────────────────────────
# Synthetic anomaly injection (label-free proxy)
# ──────────────────────────────────────────────────────────────────────

def inject_synthetic_anomalies(df: pd.DataFrame,
                                config: TuningConfig
                                ) -> Tuple[pd.DataFrame, np.ndarray]:
    """Inject known anomalies into a copy of a single-sensor time series.

    Returns (df_with_injected_values, label_mask_with_1_for_anomalies).
    Patterns match common HVAC failures:
      - point: sudden 6σ spike
      - step:  sustained 3σ offset for 12 samples (~1 hour at 5-min resolution)
      - drift: gradual +5σ ramp over 24 samples
    """
    rng = np.random.default_rng(config.synthetic_seed)
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    n = len(out)
    y = np.zeros(n, dtype=int)
    std = float(out["value"].std()) or 1.0

    # Point spikes
    if n >= 4:
        idx = rng.choice(n, size=min(config.n_point_anomalies, n // 4),
                         replace=False)
        out.loc[idx, "value"] += 6 * std
        y[idx] = 1

    # Sustained step
    for _ in range(config.n_step_anomalies):
        start = int(rng.integers(0, max(1, n - 12)))
        end = min(start + 12, n)
        out.loc[start:end, "value"] += 3 * std
        y[start:end] = 1

    # Gradual drift
    for _ in range(config.n_drift_anomalies):
        start = int(rng.integers(0, max(1, n - 24)))
        end = min(start + 24, n)
        ramp = np.linspace(0, 5 * std, end - start)
        out.loc[start:end, "value"] += ramp
        y[start:end] = 1

    return out, y


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _extract_X(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    if cols:
        return df[cols].fillna(0).values
    if "value" in df.columns:
        return df[["value"]].fillna(0).values
    raise ValueError("No usable feature columns in data")


# ──────────────────────────────────────────────────────────────────────
# Label CSV handling (supports flat + structured formats)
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
                "記錄時間", "時間", "時間戳", "record_time", "record_time"):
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


def _sweep_threshold(scores: np.ndarray, y: np.ndarray,
                     beta: float) -> Tuple[float, float]:
    """Sweep thresholds and return (best_fbeta, best_threshold)."""
    if len(scores) == 0 or y.sum() == 0:
        return 0.0, 0.95
    lo = float(np.quantile(scores, 0.50))
    hi = float(np.quantile(scores, 0.9999))
    if hi - lo < 1e-9:
        return 0.0, float(hi)
    best_fb, best_thr = 0.0, float(hi)
    for thr in np.linspace(lo, hi, 100):
        pred = (scores >= thr).astype(int)
        fb = fbeta_score(y, pred, beta=beta, zero_division=0)
        if fb > best_fb:
            best_fb, best_thr = fb, float(thr)
    return best_fb, best_thr


# ──────────────────────────────────────────────────────────────────────
# Core tuning: grid search over Isolation Forest hyperparameters
# ──────────────────────────────────────────────────────────────────────

def tune_isolation_forest(
    fit_df: pd.DataFrame,
    config: TuningConfig,
    labeled_df: Optional[pd.DataFrame] = None,
) -> Tuple[Dict, List[Dict]]:
    """Grid-search Isolation Forest hyperparameters.

    Two modes:
      1) labeled_df provided (has 'label' column, 0/1):
         fit each candidate on fit_df (assumed normal), score on labeled_df,
         pick params maximizing F-beta (beta=config.fbeta_beta, FN-averse).
      2) no labels:
         inject synthetic anomalies into fit_df, fit each candidate on clean
         fit_df, score on injected, pick params maximizing F-beta.

    Returns (best_params, history).
    """
    # ── Evaluation set ─────────────────────────────────────────────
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
            fbeta, _thr = _sweep_threshold(scores, y_eval,
                                            beta=config.fbeta_beta)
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
    """Pick a threshold for the ensemble score.

    With labels: sweep thresholds, maximize F-beta (FN-averse).
    Without labels: use the given quantile of the score distribution.
    """
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return 0.95
    if labels is not None:
        y = np.asarray(labels, dtype=int)
        if y.sum() > 0:
            best_fb, best_thr = _sweep_threshold(scores, y, beta=beta)
            if best_fb > 0:
                return best_thr
    return float(np.quantile(scores, quantile))


# ──────────────────────────────────────────────────────────────────────
# Full fit: detectors + ensemble + calibrated threshold
# ──────────────────────────────────────────────────────────────────────

def fit_pipeline(
    training_df: pd.DataFrame,
    preprocessor: TimeSeriesPreprocessor,
    config: TuningConfig,
    algorithms: List[str],
    labeled_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """Fit all detectors + ensemble + threshold into a bundle.

    Returns dict:
      {
        "detectors":       {algorithm_name: AnomalyDetector},
        "ensemble":        EnsembleManager,
        "threshold_mgr":   ThresholdManager,
        "tuning_info":     {...}
      }
    """
    processed = preprocessor.preprocess(training_df)

    # ── Fit data: exclude labeled anomalies if labels provided ──────
    if labeled_df is not None and "label" in labeled_df.columns:
        anomalies = labeled_df[labeled_df["label"] == 1]
        if not anomalies.empty:
            proc_key = (
                processed["equipment_id"].astype(str) + "::"
                + pd.to_datetime(processed["timestamp"], errors="coerce",
                                 format="mixed").dt.strftime("%Y-%m-%d %H:%M:%S")
            )
            anom_key = (
                anomalies["equipment_id"].astype(str) + "::"
                + pd.to_datetime(anomalies["timestamp"], errors="coerce",
                                 format="mixed").dt.strftime("%Y-%m-%d %H:%M:%S")
            )
            anomaly_set = set(anom_key.dropna())
            fit_df = processed[~proc_key.isin(anomaly_set)].copy()
            fit_mode = "exclude_labeled_anomalies"
        else:
            fit_df = processed.copy()
            fit_mode = "all_training"
    else:
        fit_df = processed.copy()
        fit_mode = "all_training"

    max_fit = config.max_fit_rows
    if len(fit_df) > max_fit:
        fit_df_sample = fit_df.sample(max_fit,
                                      random_state=config.random_state)
    else:
        fit_df_sample = fit_df

    # ── Tune Isolation Forest ──────────────────────────────────────
    best_if_params: Dict = {}
    if_history: List[Dict] = []
    if "isolation_forest" in algorithms:
        best_if_params, if_history = tune_isolation_forest(
            fit_df_sample, config, labeled_df=labeled_df)
        if best_if_params:
            logger.info("IF best params: %s", best_if_params)

    # ── Fit all detectors ──────────────────────────────────────────
    detectors: Dict[str, AnomalyDetector] = {}

    if "isolation_forest" in algorithms:
        try:
            det = AnomalyDetector("isolation_forest", **best_if_params)
            det.fit(fit_df_sample)
            detectors["isolation_forest"] = det
        except Exception as exc:
            logger.warning("IF fit failed: %s", exc)

    for algo in algorithms:
        if algo == "isolation_forest" or algo in detectors:
            continue
        try:
            det = AnomalyDetector(algo)
            det.fit(fit_df_sample)
            detectors[algo] = det
        except Exception as exc:
            logger.warning("%s fit failed: %s", algo, exc)

    ensemble = EnsembleManager(detectors)

    # ── Calibrate threshold ────────────────────────────────────────
    if labeled_df is not None and "label" in labeled_df.columns \
            and not labeled_df.empty:
        # Score labeled points with the fitted ensemble → F-beta sweep
        individual = {}
        for name, det in detectors.items():
            try:
                individual[name] = det.detect(labeled_df)["normalized_score"]
            except Exception:
                continue
        if individual:
            combined = ensemble.combine_scores(individual)
            y_lab = labeled_df["label"].astype(int).values
            threshold = calibrate_threshold(
                combined.values, labels=y_lab,
                quantile=config.calibration_quantile,
                beta=config.fbeta_beta,
            )
        else:
            threshold = config.calibration_quantile and 0.95
    else:
        calib_df = fit_df_sample
        individual = {}
        for name, det in detectors.items():
            try:
                individual[name] = det.detect(calib_df)["normalized_score"]
            except Exception:
                continue
        if individual:
            combined = ensemble.combine_scores(individual)
            threshold = calibrate_threshold(
                combined.values, labels=None,
                quantile=config.calibration_quantile,
            )
        else:
            threshold = 0.95

    threshold_mgr = ThresholdManager()
    threshold_mgr.type_thresholds["ensemble"] = threshold
    logger.info("Calibrated ensemble threshold = %.4f", threshold)

    tuning_info = {
        "best_if_params": best_if_params,
        "if_history": if_history,
        "threshold": threshold,
        "n_detectors": len(detectors),
        "fit_mode": fit_mode,
        "labeled_mode": labeled_df is not None,
    }

    return {
        "detectors": detectors,
        "ensemble": ensemble,
        "threshold_mgr": threshold_mgr,
        "tuning_info": tuning_info,
    }
