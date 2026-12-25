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
        for algo in self.config.anomaly_detection_algorithms:
            det = AnomalyDetector(algo)
            try:
                det.fit(training_data)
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

    def run(self, start_date: str, end_date: str) -> Dict:
        if self.batch_processor is None:
            raise RuntimeError("Call initialize_detectors() first")
        alerts = self.batch_processor.process_range(start_date, end_date)
        return {"alerts": alerts, "count": len(alerts)}
