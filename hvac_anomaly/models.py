"""Structured data models from the design document."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class TimeSeriesData:
    timestamp: pd.Timestamp
    equipment_id: str
    category: str
    system_id: str
    value: float
    units: str = ""
    date: str = ""
    year: int = 0


@dataclass
class ProcessedTimeSeries:
    timestamp: pd.Timestamp
    equipment_id: str
    normalized_value: float
    rolling_mean: float
    rolling_std: float
    seasonal_indicator: float
    is_interpolated: bool = False
    dead_sensor_flag: bool = False


@dataclass
class AnomalyScore:
    timestamp: pd.Timestamp
    equipment_id: str
    raw_score: float
    normalized_score: float
    confidence: float
    anomaly_type: str
    detection_algorithm: str
    hierarchical_level: str


@dataclass
class EnsembleAnomaly:
    timestamp: pd.Timestamp
    equipment_id: str
    final_score: float
    model_contributions: Dict[str, float] = field(default_factory=dict)
    weighted_score: float = 0.0
    consensus_level: float = 0.0


@dataclass
class AnomalyAlert:
    alert_id: str
    timestamp: pd.Timestamp
    equipment_id: str
    system_id: Optional[str]
    anomaly_type: str
    confidence_score: float
    severity_level: str
    hierarchical_context: Optional[Dict] = None
    raw_values: Dict[str, float] = field(default_factory=dict)
    processed_values: Dict[str, float] = field(default_factory=dict)
    recommended_action: str = ""
    alert_status: str = "new"


@dataclass
class PerformanceMetrics:
    precision: float
    recall: float
    f1_score: float
    false_negative_rate: float
    false_positive_rate: float
    true_positive_count: int
    false_negative_count: int
    true_negative_count: int
    false_positive_count: int
    system_level_precision: float = 0.0
    equipment_level_precision: float = 0.0
    system_level_recall: float = 0.0
    equipment_level_recall: float = 0.0
    type_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
