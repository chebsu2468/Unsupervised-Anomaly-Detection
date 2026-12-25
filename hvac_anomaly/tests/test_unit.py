"""Example-based unit tests for edge cases."""
import numpy as np
import pandas as pd

from hvac_anomaly.detection import AnomalyDetector
from hvac_anomaly.preprocessing import TimeSeriesPreprocessor
from hvac_anomaly.threshold import ThresholdManager
from hvac_anomaly.evaluation import PerformanceEvaluator
from hvac_anomaly.ensemble import EnsembleManager


def _sample(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min"),
        "equipment_id": ["EQ_1"] * n,
        "value": rng.normal(10, 1, n),
        "normalized_value": rng.normal(0, 1, n),
        "rolling_mean": rng.normal(0, 0.3, n),
        "rolling_std": rng.uniform(0, 0.5, n),
        "seasonal_indicator": np.zeros(n),
    })


def test_isolation_forest_fit_detect():
    df = _sample()
    det = AnomalyDetector("isolation_forest", n_estimators=10,
                          contamination=0.1)
    det.fit(df)
    out = det.detect(df)
    assert out["normalized_score"].between(0, 1).all()
    assert out["detection_algorithm"].iloc[0] == "isolation_forest"


def test_one_class_svm_fit_detect():
    df = _sample()
    det = AnomalyDetector("one_class_svm", nu=0.05)
    det.fit(df)
    out = det.detect(df)
    assert len(out) == len(df)


def test_lof_fit_detect():
    df = _sample()
    det = AnomalyDetector("lof", n_neighbors=10)
    det.fit(df)
    out = det.detect(df)
    assert len(out) == len(df)


def test_dead_sensor_detection():
    df = _sample(n=20)
    df["value"] = 5.0  # constant
    pre = TimeSeriesPreprocessor()
    assert "EQ_1" in pre.detect_dead_sensors(df)


def test_threshold_should_alert():
    tm = ThresholdManager(default_threshold=0.8)
    assert tm.should_alert(0.9, "default")
    assert not tm.should_alert(0.5, "default")


def test_performance_evaluator_perfect():
    ev = PerformanceEvaluator()
    m = ev.evaluate([True, False, True], [True, False, True])
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1_score == 1.0
    assert m.false_negative_rate == 0.0


def test_ensemble_weights_sum_to_one():
    df = _sample()
    dets = {
        "if": AnomalyDetector("isolation_forest", n_estimators=10).fit(df),
        "svm": AnomalyDetector("one_class_svm").fit(df),
        "lof": AnomalyDetector("lof", n_neighbors=10).fit(df),
    }
    ens = EnsembleManager(dets)
    ens.optimize_weights(df, None)
    assert abs(sum(ens.weights.values()) - 1.0) < 1e-6


def test_preprocessor_handles_missing():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=10, freq="5min"),
        "equipment_id": ["EQ"] * 10,
        "value": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0, 9.0, 10.0],
    })
    pre = TimeSeriesPreprocessor()
    out = pre.preprocess(df)
    assert not out["value"].isna().any()
    assert out["is_interpolated"].sum() == 2
