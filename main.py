import pandas as pd
from hvac_anomaly import SystemConfiguration, HVACAnomalyPipeline

cfg = SystemConfiguration(data_directory='CSV_Output',
                          output_directory='output')
p = HVACAnomalyPipeline(cfg)

raw = p.ingestion.ingest_data('2024-01-01', '2024-01-01')
print('ingested equipment:', list(raw.keys()))
if raw:
    training = pd.concat(raw.values(), ignore_index=True)
    p.initialize_detectors(training)
    r = p.run('2024-01-01', '2024-01-01')
    print('alerts:', r['count'])
    print('files:')
    for f in r['files']:
        print('  ', f)
    print('dashboard:', r['dashboard'])
