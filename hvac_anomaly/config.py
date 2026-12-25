"""Centralized system configuration."""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class SystemConfiguration:
    # Paths
    data_directory: str = "CSV_Output"
    output_directory: str = "output"
    model_directory: str = "models"
    log_directory: str = "logs"

    # Processing
    batch_size: int = 50000
    time_resolution: str = "5min"
    historical_range: Tuple[str, str] = ("2019-01-01", "2026-12-31")
    categories: List[str] = field(default_factory=lambda: ["AMB", "EXH", "MAL"])

    # Algorithms
    anomaly_detection_algorithms: List[str] = field(
        default_factory=lambda: ["isolation_forest", "one_class_svm", "lof"]
    )
    ensemble_combination_method: str = "weighted_average"
    threshold_calibration_method: str = "known_anomalies"

    # Targets
    target_false_negative_rate: float = 0.05
    maximum_false_positive_rate: float = 0.15
    minimum_recall_target: float = 0.95

    # Scheduling
    re_optimization_schedule: Dict = field(
        default_factory=lambda: {"interval_days": 30})
    alert_generation_schedule: Dict = field(
        default_factory=lambda: {"interval_hours": 24})
    performance_evaluation_schedule: Dict = field(
        default_factory=lambda: {"interval_days": 7})

    random_state: int = 42
