"""Re-Optimization Pipeline: scheduled + degradation-triggered re-fit."""
import logging
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class ReOptimizationPipeline:

    def __init__(self, schedule: Dict, components: Dict):
        self.schedule = schedule
        self.components = components
        self.version_history: List[Dict] = []
        self.last_run: Optional[datetime] = None

    def run_pipeline(self, new_data: Optional[pd.DataFrame] = None) -> Dict:
        logger.info("Running re-optimization pipeline")
        version = {
            "timestamp": datetime.now().isoformat(),
            "trigger": "scheduled" if new_data is None else "new_data",
        }
        if "grid_search" in self.components and new_data is not None:
            try:
                result = self.components["grid_search"].optimize(
                    "isolation_forest", new_data)
                version["grid_search_result"] = result
            except Exception as exc:
                logger.warning("Re-optimization failed: %s", exc)
        self.version_history.append(version)
        self.last_run = datetime.now()
        return version

    def check_performance_degradation(self, threshold: float = 0.1) -> bool:
        history = self.components.get("metrics_history", [])
        if len(history) < 2:
            return False
        recent = history[-1].get("false_negative_rate", 0.0)
        prev = history[-2].get("false_negative_rate", 0.0)
        return (recent - prev) > threshold

    def update_models(self, new_data: pd.DataFrame) -> Dict:
        return self.run_pipeline(new_data)

    def get_version_history(self) -> List[Dict]:
        return list(self.version_history)
