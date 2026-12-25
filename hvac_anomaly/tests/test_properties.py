"""Property-based tests for all 21 correctness properties."""
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, HealthCheck, strategies as st

from hvac_anomaly.ingestion import CSVSerializer
from hvac_anomaly.preprocessing import TimeSeriesPreprocessor
from hvac_anomaly.detection import AnomalyDetector
from hvac_anomaly.evaluation import PerformanceEvaluator
from hvac_anomaly.threshold import ThresholdManager
from hvac_anomaly.ensemble import EnsembleManager
from hvac_anomaly.alerts import AlertSerializer

# ---------- shared strategies ----------


@st.composite
def time_series_frames(draw, n_rows=None):
    n = n_rows or draw(st.integers(min_value=5, max_value=40))
    timestamps = pd.date_range("2024-01-01", periods=n, freq="5min")
    values = [
        draw(st.floats(min_value=-100, max_value=100,
                       allow_nan=False, allow_infinity=False))
        for _ in range(n)
    ]
    return pd.DataFrame({
        "timestamp": timestamps,
        "equipment_id": ["EQ_1"] * n,
        "value": values,
        "category": ["AMB"] * n,
        "system_id": ["SYS_1"] * n,
    })


def _prepared(n=80, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min"),
        "equipment_id": ["EQ_1"] * n,
        "value": rng.normal(10, 1, n),
    })
    pre = TimeSeriesPreprocessor()
    return pre.preprocess(df)


# ---------- Property 1 ----------

@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
@given(df=time_series_frames())
def test_property_1_csv_round_trip(df):
    csv1 = CSVSerializer.serialize(df)
    df2 = CSVSerializer.deserialize(csv1)
    csv2 = CSVSerializer.serialize(df2)
    df3 = CSVSerializer.deserialize(csv2)

    def _equivalent(a, b):
        assert list(a.columns) == list(b.columns)
        assert len(a) == len(b)
        assert np.allclose(a["value"].values.astype(float),
                           b["value"].values.astype(float),
                           rtol=1e-12, atol=1e-12)
        assert (pd.to_datetime(a["timestamp"]).values
                == pd.to_datetime(b["timestamp"]).values).all()
        for col in ("equipment_id", "category", "system_id"):
            assert (a[col].astype(str).values
                    == b[col].astype(str).values).all()

    # First round-trip: df → CSV → df is equivalent
    _equivalent(df, df2)

    # Second round-trip: df2 → CSV → df3 is also equivalent
    _equivalent(df2, df3)

    # CSV bytes are stable across re-serialization (enabled by the %.17g fix)
    assert csv1 == csv2 == CSVSerializer.serialize(df3)


# ---------- Property 2 ----------

@settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow])
@given(df=time_series_frames(n_rows=30))
def test_property_2_normalization_invariance(df):
    pre = TimeSeriesPreprocessor()
    norm = pre.normalize(df.copy())
    for eq_id, group in norm.groupby("equipment_id"):
        vals = group["normalized_value"].values
        raw = df[df["equipment_id"] == eq_id]["value"].values
        if np.std(raw) > 1e-9:
            assert abs(np.mean(vals)) < 1e-6
            assert abs(np.std(vals) - 1.0) < 1e-6


# ---------- Property 3 ----------

@settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow])
@given(df=time_series_frames(n_rows=30))
def test_property_3_interpolation_continuity(df):
    df = df.copy()
    df.loc[df.index[3], "value"] = np.nan
    pre = TimeSeriesPreprocessor()
    out = pre._handle_missing(df)
    assert not out["value"].isna().any()
    vals = out["value"].values
    lo, hi = min(vals[2], vals[4]), max(vals[2], vals[4])
    assert lo - 1e-6 <= vals[3] <= hi + 1e-6


# ---------- Property 4 ----------

@settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow])
@given(df=time_series_frames(n_rows=30))
def test_property_4_feature_engineering_consistency(df):
    pre = TimeSeriesPreprocessor()
    norm = pre.normalize(df.copy())
    f1 = pre.engineer_features(norm.copy())
    f2 = pre.engineer_features(f1.copy())
    for col in ("rolling_mean", "rolling_std", "seasonal_indicator"):
        assert np.allclose(f1[col].values, f2[col].values)


# ---------- Property 6 ----------

VALID_TYPES = {"failure", "inefficiency", "temporal", "silent"}


@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
@given(std=st.floats(0, 10), mean=st.floats(-10, 10),
       seasonal=st.floats(-2, 2), dead=st.booleans())
def test_property_6_anomaly_type_coverage(std, mean, seasonal, dead):
    det = AnomalyDetector("isolation_forest")
    row = pd.Series({
        "rolling_std": std, "rolling_mean": mean,
        "seasonal_indicator": seasonal, "dead_sensor_flag": dead,
    })
    assert det.get_anomaly_type(row) in VALID_TYPES


# ---------- Property 7 ----------

def test_property_7_grid_search_exhaustiveness():
    from hvac_anomaly.grid_search import GridSearchOptimizer
    spaces = {"isolation_forest": {
        "n_estimators": [10, 20],
        "contamination": [0.05, 0.1],
        "max_samples": ["auto", 0.5],
    }}
    opt = GridSearchOptimizer(spaces)
    df = _prepared(60, seed=1)
    opt.optimize("isolation_forest", df)
    # 2 * 2 * 2 = 8 combinations
    assert len(opt.get_search_history()) == 8


# ---------- Property 8 ----------

def test_property_8_fn_minimization_priority():
    from hvac_anomaly.grid_search import GridSearchOptimizer
    spaces = {"isolation_forest": {
        "n_estimators": [10, 20],
        "contamination": [0.05, 0.1],
    }}
    opt = GridSearchOptimizer(spaces)
    df = _prepared(80, seed=2)
    result = opt.optimize("isolation_forest", df)
    history = opt.get_search_history()
    assert result["best_score"] == history["score"].min()


# ---------- Property 9 ----------

def test_property_9_ensemble_weight_optimization():
    df = _prepared(80, seed=3)
    dets = {
        "if": AnomalyDetector("isolation_forest", n_estimators=10).fit(df),
        "svm": AnomalyDetector("one_class_svm").fit(df),
        "lof": AnomalyDetector("lof", n_neighbors=10).fit(df),
    }
    ens = EnsembleManager(dets)
    ens.optimize_weights(df, None)
    assert abs(sum(ens.weights.values()) - 1.0) < 1e-6
    # Contribution percentages are interpretable as weights
    assert all(w >= 0 for w in ens.get_model_contributions().values())


# ---------- Property 10 ----------

def test_property_10_context_aware_adaptation():
    df = _prepared(60, seed=4)
    dets = {
        "isolation_forest": AnomalyDetector(
            "isolation_forest", n_estimators=10).fit(df),
        "lof": AnomalyDetector("lof", n_neighbors=10).fit(df),
    }
    ens = EnsembleManager(dets)
    ens.weights = {"isolation_forest": 0.5, "lof": 0.5}
    w_fail = ens.adapt_weights("failure", "AMB")
    w_silent = ens.adapt_weights("silent", "AMB")
    assert w_fail["isolation_forest"] > w_fail["lof"]
    assert w_silent["lof"] > w_silent["isolation_forest"]
    assert abs(sum(w_fail.values()) - 1.0) < 1e-6
    assert abs(sum(w_silent.values()) - 1.0) < 1e-6


# ---------- Property 11 ----------

def test_property_11_threshold_calibration():
    tm = ThresholdManager()
    known = pd.Series([0.85, 0.9, 0.95])
    t_fail = tm.calibrate(pd.Series([0.1, 0.2, 0.9]), known,
                          anomaly_type="failure")
    assert t_fail <= min(known)
    t_ineff = tm.calibrate(pd.Series([0.3]), None,
                           anomaly_type="inefficiency")
    assert tm.get_threshold("failure") == t_fail
    assert tm.get_threshold("inefficiency") == t_ineff
    assert t_fail != t_ineff


# ---------- Property 12 ----------

def test_property_12_conservative_fallback():
    tm = ThresholdManager(default_threshold=0.9)
    t = tm.calibrate(pd.Series([0.3]), None, anomaly_type="silent")
    assert t == 0.9  # default, no borrowing from other categories
    assert "silent" in tm.type_thresholds


# ---------- Property 13 ----------

@settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow])
@given(
    preds=st.lists(st.booleans(), min_size=5, max_size=50),
    acts=st.lists(st.booleans(), min_size=5, max_size=50),
)
def test_property_13_metrics_correctness(preds, acts):
    n = min(len(preds), len(acts))
    p, a = preds[:n], acts[:n]
    ev = PerformanceEvaluator()
    m = ev.evaluate(p, a)
    tp = sum(1 for pi, ai in zip(p, a) if pi and ai)
    fp = sum(1 for pi, ai in zip(p, a) if pi and not ai)
    fn = sum(1 for pi, ai in zip(p, a) if not pi and ai)
    ref_p = tp / (tp + fp) if (tp + fp) else 0.0
    ref_r = tp / (tp + fn) if (tp + fn) else 0.0
    ref_f1 = (2 * ref_p * ref_r / (ref_p + ref_r)
              if (ref_p + ref_r) else 0.0)
    ref_fnr = fn / (fn + tp) if (fn + tp) else 0.0
    assert abs(m.precision - ref_p) < 1e-9
    assert abs(m.recall - ref_r) < 1e-9
    assert abs(m.f1_score - ref_f1) < 1e-9
    assert abs(m.false_negative_rate - ref_fnr) < 1e-9


# ---------- Property 15 ----------

@settings(max_examples=20, suppress_health_check=[HealthCheck.too_slow])
@given(n_alerts=st.integers(1, 10))
def test_property_15_alert_serialization(n_alerts):
    alerts = [{
        "alert_id": str(i),
        "timestamp": "2024-01-01 00:00:00",
        "equipment_id": "EQ_1",
        "anomaly_type": "failure",
        "confidence_score": 0.9,
        "severity_level": "high",
    } for i in range(n_alerts)]
    csv_text = AlertSerializer.to_csv(alerts)
    json_text = AlertSerializer.to_json(alerts)
    assert len(AlertSerializer.from_csv(csv_text)) == n_alerts
    assert len(AlertSerializer.from_json(json_text)) == n_alerts


# ---------- Property 16 ----------

def test_property_16_missing_context_immediate_emit(tmp_path):
    from hvac_anomaly.alerts import AlertGenerator
    gen = AlertGenerator(str(tmp_path))
    alert = gen.format_alert(
        {"timestamp": "2024-01-01", "equipment_id": "EQ_X",
         "anomaly_type": "failure", "confidence_score": 0.9})
    assert alert["equipment_id"] == "EQ_X"
    assert "hierarchical_context" not in alert


# ---------- Property 17 ----------

def test_property_17_output_organization(tmp_path):
    from hvac_anomaly.alerts import AlertGenerator
    from pathlib import Path
    gen = AlertGenerator(str(tmp_path))
    alerts = [{"alert_id": "1", "timestamp": "2024-01-01"}]
    p1 = gen.generate_csv(alerts, "2024-01-01", "AMB")
    p2 = gen.generate_csv(alerts, "2024-01-02", "EXH")
    assert Path(p1).exists() and "AMB" in p1 and "2024-01-01" in p1
    assert Path(p2).exists() and "EXH" in p2 and "2024-01-02" in p2


# ---------- Property 19 ----------

def test_property_19_reoptimization_triggers():
    from hvac_anomaly.reoptimization import ReOptimizationPipeline
    pipeline = ReOptimizationPipeline({"interval_days": 30}, {})
    v1 = pipeline.run_pipeline()
    assert v1["trigger"] == "scheduled"
    import pandas as pd
    df = _prepared(60, seed=5)
    v2 = pipeline.run_pipeline(df)
    assert v2["trigger"] == "new_data"
    assert len(pipeline.get_version_history()) == 2


# ---------- Property 20 ----------

def test_property_20_visualization_encoding_consistency():
    from hvac_anomaly.visualization import VisualizationEngine
    # All defined anomaly types must have unique colors
    colors = VisualizationEngine.ANOMALY_COLORS
    assert set(colors.keys()) == VALID_TYPES
    assert len(set(colors.values())) == len(colors)


# ---------- Property 21 ----------

def test_property_21_error_handling_continuity(tmp_path):
    from hvac_anomaly.ingestion import DataIngestionEngine
    day_dir = tmp_path / "AMB" / "2024-01-01"
    day_dir.mkdir(parents=True)
    good = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=5, freq="5min"),
        "equipment_id": ["EQ_1"] * 5,
        "value": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    good.to_csv(day_dir / "good.csv", index=False)
    # Malformed file (no timestamp column)
    (day_dir / "bad.csv").write_text("not_a,timestamp\nhello,world\n")

    engine = DataIngestionEngine(str(tmp_path), ["AMB"])
    result = engine.ingest_data("2024-01-01", "2024-01-01")
    assert "EQ_1" in result
