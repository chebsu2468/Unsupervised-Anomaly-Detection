import pandas as pd
from hvac_anomaly import SystemConfiguration, HVACAnomalyPipeline

config = SystemConfiguration(
    data_directory="CSV_Output",
    output_directory="output",
)
pipeline = HVACAnomalyPipeline(config)

raw = pipeline.ingestion.ingest_data("2019-01-01", "2019-12-31")
if raw:
    training = pd.concat(raw.values(), ignore_index=True)
    pipeline.initialize_detectors(training)
    result = pipeline.run("2019-01-01", "2020-12-31")
    print(f"Detected {result['count']} anomalies")
