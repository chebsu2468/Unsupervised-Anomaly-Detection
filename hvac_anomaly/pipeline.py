"""End-to-end pipeline wiring all 11 components together."""
import logging
from typing import Dict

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
from .preprocessing import TimeSeriesPreprocessor
from .reoptimization import ReOptimizationPipeline
from .threshold import ThresholdManager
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

    def initialize_detectors(self, training_data: pd.DataFrame) -> None:
        # Feature engineering must happen before fit, so the detector's
        # training feature space matches what _process_batch feeds at detect time.
        processed = self.preprocessor.preprocess(training_data)

        # OCSVM on 173k rows is O(n^2..n^3) — subsample for speed.
        # This is a known MVP simplification; use per-equipment fit later.
        max_fit_rows = 20_000
        fit_df = (processed.sample(max_fit_rows, random_state=self.config.random_state)
                  if len(processed) > max_fit_rows else processed)

        for algo in self.config.anomaly_detection_algorithms:
            det = AnomalyDetector(algo)
            try:
                det.fit(fit_df)
                self.detectors[algo] = det
            except Exception as exc:
                logger.warning("Failed to fit %s: %s", algo, exc)

        self.ensemble = EnsembleManager(self.detectors)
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

    def _group_alerts(self, alerts):
        from collections import defaultdict
        groups = defaultdict(list)
        for alert in alerts:
            ts = pd.to_datetime(alert.get("timestamp"), errors="coerce")
            date = ts.strftime("%Y-%m-%d") if pd.notna(ts) else "unknown"
            category = alert.get("category") or "MISC"
            groups[(date, category)].append(alert)
        return groups

    def _group_alerts(self, alerts):
        from collections import defaultdict
        groups = defaultdict(list)
        for alert in alerts:
            ts = pd.to_datetime(alert.get("timestamp"), errors="coerce")
            date = ts.strftime("%Y-%m-%d") if pd.notna(ts) else "unknown"
            category = alert.get("category") or "MISC"
            groups[(date, category)].append(alert)
        return groups

    def run(self, start_date: str, end_date: str) -> Dict:
        if self.batch_processor is None:
            raise RuntimeError("Call initialize_detectors() first")
        alerts = self.batch_processor.process_range(start_date, end_date)

        files = []
        for (date, category), group in self._group_alerts(alerts).items():
            files.append(self.alert_gen.generate_csv(group, date, category))
            files.append(self.alert_gen.generate_json(group, date, category))

        raw = self.ingestion.ingest_data(start_date, end_date)
        dashboard = self.visualization.create_dashboard(raw, {"alerts": alerts})

        return {
            "alerts": alerts,
            "count": len(alerts),
            "files": files,
            "dashboard": dashboard,
        }

    def initialize_detectors(self, training_data: pd.DataFrame) -> None:
        processed = self.preprocessor.preprocess(training_data)
        max_fit_rows = 20_000
        fit_df = (processed.sample(max_fit_rows, random_state=self.config.random_state)
                  if len(processed) > max_fit_rows else processed)

        for algo in self.config.anomaly_detection_algorithms:
            det = AnomalyDetector(algo)
            try:
                det.fit(fit_df)
                self.detectors[algo] = det
            except Exception as exc:
                logger.warning("Failed to fit %s: %s", algo, exc)

        self.ensemble = EnsembleManager(self.detectors)
        # ── Calibrate the ensemble threshold on training combined scores ──
        if self.detectors:
            train_individual = {
                name: det.detect(processed)["normalized_score"]
                for name, det in self.detectors.items()
            }
            train_combined = self.ensemble.combine_scores(train_individual)
            # 99.9th percentile: alerts on top ~0.1% of normal scores
            threshold = float(train_combined.quantile(0.999))
            self.threshold_mgr.type_thresholds["ensemble"] = threshold
            logger.info("Calibrated ensemble threshold=%.4f", threshold)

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
