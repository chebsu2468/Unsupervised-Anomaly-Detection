"""End-to-end pipeline wiring all 11 components together."""
import logging
from typing import Dict, List, Optional

import pandas as pd

from .alerts import AlertGenerator
from .batch import BatchProcessor
from .config import SystemConfiguration
from .detection import AnomalyDetector
from .ensemble import EnsembleManager
from .evaluation import PerformanceEvaluator
from .grid_search import GridSearchOptimizer
from .hierarchical import HierarchicalAnalyzer
from .ingestion import DataIngestionEngine
from .model_store import load as _load_models, save as _save_models
from .preprocessing import TimeSeriesPreprocessor
from .reoptimization import ReOptimizationPipeline
from .scanner import scan_date as _scan_date, score_date as _score_date
from .threshold import ThresholdManager
from .tuning import TuningConfig, fit_pipeline as _fit_pipeline
from .visualization import VisualizationEngine

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_SPACES = {
    "isolation_forest": {
        "n_estimators": [50, 100],
        "contamination": [0.01, 0.05],
        "max_samples": ["auto", 0.5],
    },
    "one_class_svm": {
        "nu": [0.01, 0.05, 0.1],
        "gamma": ["scale", 0.1],
    },
    "lof": {
        "n_neighbors": [10, 20, 30],
        "contamination": [0.01, 0.05],
    },
}


class HVACAnomalyPipeline:

    def __init__(self, config: SystemConfiguration = None):
        self.config = config or SystemConfiguration()
        self.ingestion = DataIngestionEngine(
            self.config.data_directory, self.config.categories)
        self.preprocessor = TimeSeriesPreprocessor()
        self.detectors: Dict[str, AnomalyDetector] = {}
        self.hierarchical = None
        self.ensemble = None
        self.threshold_mgr = ThresholdManager()
        self.evaluator = PerformanceEvaluator()
        self.alert_gen = AlertGenerator(self.config.output_directory)
        self.visualization = VisualizationEngine(self.config.output_directory)
        self.grid_search = GridSearchOptimizer(DEFAULT_SEARCH_SPACES)
        self.reoptimizer = None
        self.batch_processor = None
        self.last_tuning_info: Dict = {}
        self.last_processed_df: Optional[pd.DataFrame] = None

    # ─────────────────────────────────────────────────────────────────
    # Training / tuning
    # ─────────────────────────────────────────────────────────────────

    def initialize_detectors(
        self,
        training_data: pd.DataFrame,
        tuning_config: Optional[TuningConfig] = None,
        labeled_df: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """Tune + fit + calibrate. Iterates normalizations internally."""
        config = tuning_config or TuningConfig()

        result = _fit_pipeline(
            training_df=training_data,
            preprocessor=self.preprocessor,
            config=config,
            algorithms=self.config.anomaly_detection_algorithms,
            labeled_df=labeled_df,
        )

        self.detectors = result["detectors"]
        self.ensemble = result["ensemble"]
        self.threshold_mgr = result["threshold_mgr"]
        self.last_tuning_info = result["tuning_info"]
        self.last_processed_df = result.get("processed_df")

        if "preprocessor" in result and result["preprocessor"] is not None:
            self.preprocessor = result["preprocessor"]

        hierarchy = self.ingestion.get_hierarchical_structure()
        self.hierarchical = HierarchicalAnalyzer(hierarchy)
        self.reoptimizer = ReOptimizationPipeline(
            self.config.re_optimization_schedule,
            {"grid_search": self.grid_search, "evaluator": self.evaluator},
        )
        self.batch_processor = BatchProcessor(
            self.ingestion, self.preprocessor, self.detectors,
            self.ensemble, self.threshold_mgr, self.alert_gen,
            batch_size=self.config.batch_size,
        )
        return self.last_tuning_info

    # ─────────────────────────────────────────────────────────────────
    # Model persistence
    # ─────────────────────────────────────────────────────────────────

    def save_models(self, train_date: str = "",
                    filename: Optional[str] = None) -> str:
        if not self.detectors:
            raise RuntimeError(
                "Nothing to save — call initialize_detectors first")
        payload = {
            "version": 3,
            "train_date": train_date,
            "detectors": self.detectors,
            "ensemble": self.ensemble,
            "threshold_mgr": self.threshold_mgr,
            "tuning_info": self.last_tuning_info,
            "preprocessor_config": {
                "interpolation_method": self.preprocessor.interpolation_method,
                "rolling_window": self.preprocessor.rolling_window,
                "normalization": self.preprocessor.normalization,
            },
        }
        path = _save_models(self.config.model_directory, payload,
                            filename=filename)
        logger.info("Saved models → %s", path)
        return str(path)

    def load_models(self, filename: Optional[str] = None) -> Optional[Dict]:
        payload = _load_models(self.config.model_directory,
                               filename=filename)
        if payload is None:
            return None
        self.detectors = payload["detectors"]
        self.ensemble = payload["ensemble"]
        self.threshold_mgr = payload["threshold_mgr"]
        self.last_tuning_info = payload.get("tuning_info", {})

        pre_config = payload.get("preprocessor_config")
        if pre_config:
            self.preprocessor = TimeSeriesPreprocessor(**pre_config)
            logger.info("Loaded preprocessor config: %s", pre_config)
        else:
            logger.info("Loaded model has no preprocessor_config; "
                        "using default zscore normalization")

        self.reoptimizer = ReOptimizationPipeline(
            self.config.re_optimization_schedule,
            {"grid_search": self.grid_search, "evaluator": self.evaluator},
        )
        self.batch_processor = BatchProcessor(
            self.ingestion, self.preprocessor, self.detectors,
            self.ensemble, self.threshold_mgr, self.alert_gen,
            batch_size=self.config.batch_size,
        )
        logger.info("Loaded models (filename=%s, train_date=%s)",
                    filename or "default", payload.get("train_date"))
        return payload

    # ─────────────────────────────────────────────────────────────────
    # Scoring
    # ─────────────────────────────────────────────────────────────────

    def score_date(self, date: str):
        """Score a date in memory. Returns (alerts, scores_df, threshold, n_sensors)."""
        if not self.detectors:
            raise RuntimeError(
                "Call initialize_detectors or load_models first")
        return _score_date(self, date)

    def scan_date(self, date: str, output_dir: Optional[str] = None,
                  write: bool = True) -> Dict:
        """Score a date.

        write=True  → compute + write scores/alerts/meta to disk
        write=False → compute only, all results returned in memory (fast)
        """
        if not self.detectors:
            raise RuntimeError(
                "Call initialize_detectors or load_models first")
        out = output_dir or self.config.output_directory

        if write:
            return _scan_date(self, date, out)

        # ← in-memory only — no files created, no disk I/O
        alerts, scores_df, threshold, n_sensors = _score_date(self, date)
        return {
            "date": date,
            "alerts": alerts,
            "scores_df": scores_df,
            "threshold": threshold,
            "n_sensors": n_sensors,
            "n_alerts": len(alerts),
            "files": [],
            "scores_path": None,
            "meta_path": None,
        }

    # ─────────────────────────────────────────────────────────────────
    # Legacy range-run API
    # ─────────────────────────────────────────────────────────────────

    def run(self, start_date: str, end_date: str) -> Dict:
        if self.batch_processor is None:
            raise RuntimeError(
                "Call initialize_detectors or load_models first")

        if start_date == end_date:
            result = self.scan_date(start_date)
            return {
                "alerts": result["alerts"],
                "count": len(result["alerts"]),
                "files": result["files"],
                "threshold": result["threshold"],
            }

        all_alerts: List[Dict] = []
        all_files: List[str] = []
        for date in pd.date_range(start_date, end_date).strftime("%Y-%m-%d"):
            r = self.scan_date(date)
            all_alerts.extend(r["alerts"])
            all_files.extend(r["files"])
        return {"alerts": all_alerts, "count": len(all_alerts),
                "files": all_files}
