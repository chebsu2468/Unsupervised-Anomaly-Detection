"""Alert Generator: CSV/JSON outputs organized by date and category."""
import json
import uuid
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


class AlertGenerator:

    _DEFAULT_COLUMNS = [
        "alert_id", "timestamp", "equipment_id", "system_id",
        "anomaly_type", "confidence_score", "severity_level",
        "recommended_action", "alert_status",
    ]

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- formatting ----------------------------------------------------

    def format_alert(self, anomaly: Dict,
                     context: Optional[Dict] = None) -> Dict:
        alert = {
            "alert_id": str(uuid.uuid4()),
            "timestamp": str(anomaly.get("timestamp")),
            "equipment_id": anomaly.get("equipment_id"),
            "system_id": anomaly.get("system_id"),
            "category": anomaly.get("category", "MISC"),  # ← add
            "anomaly_type": anomaly.get("anomaly_type", "unknown"),
            "confidence_score": float(anomaly.get("confidence_score", 0.0)),
            "severity_level": anomaly.get("severity_level", "medium"),
            "recommended_action": anomaly.get(
                "recommended_action", "Inspect equipment"),
            "alert_status": "new",
        }
        if context:
            alert["hierarchical_context"] = context
        return alert

    # ---- writers -------------------------------------------------------

    def generate_csv(self, alerts: List[Dict], date: str,
                     category: str) -> str:
        out_dir = self.output_dir / category / date
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"alerts_{date}.csv"
        if alerts:
            df = pd.DataFrame(alerts)
        else:
            df = pd.DataFrame(columns=self._DEFAULT_COLUMNS)
        df.to_csv(path, index=False)
        return str(path)

    def generate_json(self, alerts: List[Dict], date: str,
                      category: str) -> str:
        out_dir = self.output_dir / category / date
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"alerts_{date}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(alerts, fh, indent=2, default=str)
        return str(path)

    def organize_outputs(self, base_path: str) -> None:
        Path(base_path).mkdir(parents=True, exist_ok=True)


class AlertSerializer:
    """Round-trip CSV / JSON serializer for alerts."""

    @staticmethod
    def to_csv(alerts: List[Dict]) -> str:
        if not alerts:
            return ""
        return pd.DataFrame(alerts).to_csv(index=False)

    @staticmethod
    def from_csv(csv_text: str) -> List[Dict]:
        return pd.read_csv(StringIO(csv_text)).to_dict(orient="records")

    @staticmethod
    def to_json(alerts: List[Dict]) -> str:
        return json.dumps(alerts, default=str)

    @staticmethod
    def from_json(json_text: str) -> List[Dict]:
        return json.loads(json_text)
