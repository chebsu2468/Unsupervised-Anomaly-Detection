# HVAC Anomaly Detection System with Grid Search Optimization

A comprehensive unsupervised anomaly detection system for HVAC and building systems with systematic hyperparameter optimization.

## Overview

This system detects multiple types of anomalies in building systems (HVAC, chillers, power distribution) using hierarchical analysis and grid search optimization. It processes 5-minute interval time-series data from 2019-2026, focusing on minimizing false negatives while providing comprehensive visualization and alerting capabilities.

## Key Features

- **Hierarchical Detection**: System-level → equipment-level anomaly detection
- **Multiple Anomaly Types**: Equipment failures, operational inefficiencies, time-based anomalies, silent failures
- **Grid Search Optimization**: Systematic hyperparameter tuning for all models
- **Ensemble Methods**: Optimized weighting of multiple detection algorithms
- **False Negative Minimization**: Primary success criterion prioritizing missed anomaly reduction
- **Automated Re-optimization**: Periodic model updates with new data
- **Comprehensive Visualization**: Interactive dashboards with drill-down capabilities
- **Alert Generation**: CSV/JSON outputs with detailed anomaly information

## Architecture

The system follows a modular pipeline architecture:

```
Data Ingestion → Preprocessing → Feature Engineering → 
Anomaly Detection → Ensemble Combination → Threshold Application → 
Alert Generation → Visualization → Performance Evaluation
```

### Core Components

1. **Data Ingestion Engine**: Parses CSV files from AMB/EXH/MAL categories (2019-2026)
2. **Time Series Preprocessor**: Handles missing values, normalization, feature engineering
3. **Anomaly Detector**: Multiple algorithms (Isolation Forest, One-Class SVM, LOF)
4. **Hierarchical Analyzer**: System and equipment level analysis
5. **Grid Search Optimizer**: Hyperparameter tuning with cross-validation
6. **Ensemble Manager**: Weighted combination of detection algorithms
7. **Threshold Manager**: Calibration using known anomalies
8. **Performance Evaluator**: Metrics calculation with false negative focus
9. **Alert Generator**: CSV/JSON output with hierarchical context
10. **Visualization Engine**: Interactive dashboards and plots
11. **Re-optimization Pipeline**: Automated model updates

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Unsupervised-Anomaly-Detection

# Install dependencies
pip install -r hvac_anomaly/requirements.txt

# For development with testing
pip install pytest hypothesis pandas numpy scikit-learn plotly
```

## Data Structure

The system expects data organized as:
```
CSV_Output/
├── AMB/
│   ├── 886-002-AMB-110-00100-DAL-2019-01-01/
│   │   ├── R_1_冰水機.csv
│   │   ├── R_2_冰水機.csv
│   │   └── ...
│   └── ...
├── EXH/
└── MAL/
```

Each CSV file contains 5-minute interval data with columns:
- `記錄時間` (timestamp)
- Equipment-specific measurements (e.g., `冰水機耗電量(kW)`, `冰水機負載率(%)`)

## Usage

### Basic Pipeline Execution

```python
from hvac_anomaly.pipeline import AnomalyDetectionPipeline

# Initialize pipeline
pipeline = AnomalyDetectionPipeline(
    data_path="CSV_Output",
    categories=["AMB", "EXH", "MAL"],
    start_date="2019-01-01",
    end_date="2024-12-31"
)

# Run complete pipeline
results = pipeline.run()

# Access results
anomalies = results["anomalies"]
alerts = results["alerts"]
metrics = results["performance_metrics"]
```

### Individual Component Usage

```python
# Data ingestion
from hvac_anomaly.ingestion import DataIngestionEngine
engine = DataIngestionEngine("CSV_Output", ["AMB"])
data = engine.ingest_data("2024-01-01", "2024-01-31")

# Anomaly detection with grid search
from hvac_anomaly.grid_search import GridSearchOptimizer
from hvac_anomaly.detection import AnomalyDetector

optimizer = GridSearchOptimizer()
best_params = optimizer.optimize("isolation_forest", training_data)

detector = AnomalyDetector("isolation_forest", **best_params)
anomaly_scores = detector.detect(test_data)

# Alert generation
from hvac_anomaly.alerts import AlertGenerator
alerts = AlertGenerator("output/alerts")
alerts.generate(anomaly_scores, date="2024-01-01", category="AMB")
```

### Command Line Interface

```bash
# Process specific date range
python main.py --start 2024-01-01 --end 2024-01-31 --categories AMB EXH

# Run with grid search optimization
python main.py --optimize --minimize-fn

# Generate visualizations
python plot_alerts_gui.py --date 2024-01-01 --category AMB

# Batch historical analysis
python batch.py --start 2019-01-01 --end 2024-12-31
```

## Testing

The system includes comprehensive property-based testing for all 21 correctness properties:

```bash
# Run all tests
pytest hvac_anomaly/tests/ -v

# Run property-based tests
pytest hvac_anomaly/tests/test_properties_complete.py -v

# Run unit tests
pytest hvac_anomaly/tests/test_unit.py -v

# Generate coverage report
pytest --cov=hvac_anomaly --cov-report=html
```

### Property-Based Testing

The system implements 21 correctness properties covering:

1. **CSV Data Round-Trip Integrity**
2. **Time Series Normalization Invariance**
3. **Missing Value Interpolation Continuity**
4. **Feature Engineering Consistency**
5. **Hierarchical Anomaly Detection Consistency**
6. **Anomaly Type Classification Coverage**
7. **Grid Search Exhaustiveness**
8. **False Negative Minimization Priority**
9. **Ensemble Weight Optimization**
10. **Context-Aware Weight Adaptation**
11. **Threshold Calibration with Known Anomalies**
12. **Conservative Threshold Fallback**
13. **Performance Metric Calculation Correctness**
14. **Hierarchical Performance Evaluation**
15. **Alert Serialization Format Consistency**
16. **Missing Context Alert Handling**
17. **Output Organization by Date and Category**
18. **Batch Processing Historical Consistency**
19. **Re-optimization Trigger Consistency**
20. **Visualization Data Encoding Consistency**
21. **Error Handling Continuity**

## Configuration

Configuration is managed through YAML files:

```yaml
# config.yaml
data:
  path: "CSV_Output"
  categories: ["AMB", "EXH", "MAL"]
  date_range:
    start: "2019-01-01"
    end: "2024-12-31"

grid_search:
  algorithms:
    isolation_forest:
      n_estimators: [10, 50, 100]
      contamination: [0.05, 0.1, 0.2]
    one_class_svm:
      nu: [0.05, 0.1, 0.2]
      kernel: ["rbf", "linear"]

thresholds:
  default: 0.9
  anomaly_types:
    failure: 0.85
    inefficiency: 0.8
    temporal: 0.75
    silent: 0.95

output:
  alerts_path: "output/alerts"
  visualizations_path: "output/visualizations"
  reports_path: "output/reports"
```

## Requirements Traceability

The implementation satisfies all requirements from the specification:

- ✅ **Requirement 1**: Data ingestion from CSV files (2019-2026)
- ✅ **Requirement 2**: Time series preprocessing with 5-minute intervals
- ✅ **Requirement 3**: Hierarchical anomaly detection
- ✅ **Requirement 4**: Multiple anomaly type detection
- ✅ **Requirement 5**: Grid search hyperparameter optimization
- ✅ **Requirement 6**: Ensemble methods with optimized weighting
- ✅ **Requirement 7**: Semi-supervised threshold setting
- ✅ **Requirement 8**: Performance evaluation focusing on false negatives
- ✅ **Requirement 9**: Automated re-optimization pipeline
- ✅ **Requirement 10**: Visualization dashboards
- ✅ **Requirement 11**: Alert generation (CSV/JSON)
- ✅ **Requirement 12**: Batch historical analysis
- ✅ **Requirement 13**: CSV parser/serializer with round-trip property

## Output Structure

```
output/
├── alerts/
│   ├── 2024-01-01/
│   │   ├── AMB_alerts.csv
│   │   └── AMB_alerts.json
│   └── 2024-01-02/
├── visualizations/
│   ├── system_dashboard.html
│   ├── equipment_drilled.html
│   └── performance_metrics.html
├── reports/
│   ├── performance_report_2024-01.csv
│   └── historical_analysis_2019-2024.pdf
└── models/
    ├── isolation_forest_20240101.pkl
    └── ensemble_weights_20240101.json
```

## Performance Metrics

The system tracks:
- **False Negative Rate**: Primary success metric (minimized)
- **Precision**: Correct anomaly detections
- **Recall**: True anomalies detected
- **F1-Score**: Balanced metric
- **Confusion Matrices**: Per anomaly type
- **Hierarchical Performance**: System vs equipment level

## Development

### Project Structure
```
hvac_anomaly/
├── __init__.py
├── alerts.py              # Alert generation and serialization
├── batch.py              # Batch processing for historical data
├── config.py             # Configuration management
├── detection.py          # Anomaly detection algorithms
├── ensemble.py           # Ensemble combination and weighting
├── evaluation.py         # Performance evaluation metrics
├── grid_search.py        # Hyperparameter optimization
├── hierarchical.py       # Hierarchical analysis
├── ingestion.py          # Data ingestion and CSV parsing
├── model_store.py        # Model persistence
├── models.py             # Data models and structures
├── pipeline.py           # Main pipeline integration
├── preprocessing.py      # Time series preprocessing
├── reoptimization.py     # Automated re-optimization
├── requirements.txt      # Dependencies
├── scanner.py           # Data scanning utilities
├── threshold.py         # Threshold management
├── tuning.py            # Model tuning utilities
├── visualization.py     # Visualization engine
└── tests/
    ├── conftest.py
    ├── test_properties.py      # Property-based tests
    ├── test_properties_complete.py # Complete property tests
    └── test_unit.py            # Unit tests
```

### Adding New Algorithms

```python
# 1. Implement detector class
from hvac_anomaly.detection import BaseDetector

class NewAlgorithmDetector(BaseDetector):
    def __init__(self, **params):
        super().__init__("new_algorithm", params)
    
    def fit(self, data):
        # Training implementation
        pass
    
    def detect(self, data):
        # Detection implementation
        pass
    
    def get_anomaly_type(self, row):
        # Type classification
        pass

# 2. Add to grid search configuration
grid_config = {
    "new_algorithm": {
        "param1": [value1, value2],
        "param2": [value3, value4]
    }
}

# 3. Integrate into ensemble
ensemble = EnsembleManager({
    "isolation_forest": detector1,
    "new_algorithm": new_detector
})
```

## License

[Your License Here]

## Contact

[Your Contact Information]
