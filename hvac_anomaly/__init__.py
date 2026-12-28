"""HVAC Anomaly Detection System with Grid Search Optimization."""

__version__ = "0.2.0"

# ── Core data / config ────────────────────────────────────────────────
from .config import SystemConfiguration
from .models import (
    TimeSeriesData, ProcessedTimeSeries, AnomalyScore,
    EnsembleAnomaly, AnomalyAlert, PerformanceMetrics,
)

# ── Pipeline components ───────────────────────────────────────────────
from .ingestion import DataIngestionEngine, CSVSerializer
from .preprocessing import TimeSeriesPreprocessor
from .detection import AnomalyDetector
from .hierarchical import HierarchicalAnalyzer
from .grid_search import GridSearchOptimizer
from .ensemble import EnsembleManager
from .threshold import ThresholdManager
from .evaluation import PerformanceEvaluator
from .alerts import AlertGenerator, AlertSerializer
from .visualization import VisualizationEngine
from .reoptimization import ReOptimizationPipeline
from .batch import BatchProcessor

# ── Tuning (Isolation Forest methodology) ────────────────────────────
from .tuning import (
    TuningConfig,
    fit_pipeline,
    tune_isolation_forest,
    calibrate_threshold,
    inject_synthetic_anomalies,
    build_labeled_df,
)

# ── Model persistence ────────────────────────────────────────────────
from .model_store import (
    save as save_models,
    load as load_models,
)

# ── Scanner ──────────────────────────────────────────────────────────
from .scanner import (
    scan_date,
    score_date,
    write_date_outputs,
)

# ── Orchestrator (import last — depends on everything above) ─────────
from .pipeline import HVACAnomalyPipeline

__all__ = [
    # Config + data models
    "SystemConfiguration",
    "TimeSeriesData", "ProcessedTimeSeries", "AnomalyScore",
    "EnsembleAnomaly", "AnomalyAlert", "PerformanceMetrics",
    # Components
    "DataIngestionEngine", "CSVSerializer",
    "TimeSeriesPreprocessor", "AnomalyDetector",
    "HierarchicalAnalyzer", "GridSearchOptimizer",
    "EnsembleManager", "ThresholdManager",
    "PerformanceEvaluator", "AlertGenerator", "AlertSerializer",
    "VisualizationEngine", "ReOptimizationPipeline",
    "BatchProcessor",
    # Tuning
    "TuningConfig", "fit_pipeline", "tune_isolation_forest",
    "calibrate_threshold", "inject_synthetic_anomalies", "build_labeled_df",
    # Persistence
    "save_models", "load_models",
    # Scoring
    "scan_date", "score_date", "write_date_outputs",
    # Orchestrator
    "HVACAnomalyPipeline",
]
