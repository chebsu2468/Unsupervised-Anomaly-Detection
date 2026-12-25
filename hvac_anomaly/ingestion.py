"""Data Ingestion Engine + CSV round-trip serializer."""
import logging
import re
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class DataIngestionEngine:
    """Traverses CSV_Output/{category}/{date}/ files."""

    def __init__(self, base_path: str, categories: List[str]):
        self.base_path = Path(base_path)
        self.categories = categories

    def _discover_dates(self, category: str) -> List[str]:
        cat_dir = self.base_path / category
        if not cat_dir.exists():
            logger.warning("Category directory missing: %s", cat_dir)
            return []
        return sorted(
            e.name for e in cat_dir.iterdir()
            if e.is_dir() and _DATE_PATTERN.match(e.name)
        )

    def _parse_csv(self, file_path: Path) -> Optional[pd.DataFrame]:
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            logger.error("Failed to parse CSV %s: %s", file_path, exc)
            return None
        if df.empty or "timestamp" not in df.columns:
            logger.warning("CSV missing required 'timestamp' column: %s",
                           file_path)
            return None
        return df

    def validate_csv_structure(self, file_path: str) -> bool:
        return self._parse_csv(Path(file_path)) is not None

    def ingest_data(self, start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        equipment_frames: Dict[str, pd.DataFrame] = {}
        for category in self.categories:
            for date in self._discover_dates(category):
                if not (start_date <= date <= end_date):
                    continue
                day_dir = self.base_path / category / date
                for csv_file in sorted(day_dir.glob("*.csv")):
                    df = self._parse_csv(csv_file)
                    if df is None:
                        continue
                    df = self._annotate(df, category, date, csv_file.stem)
                    for eq_id, group in df.groupby("equipment_id"):
                        if eq_id in equipment_frames:
                            equipment_frames[eq_id] = pd.concat(
                                [equipment_frames[eq_id], group],
                                ignore_index=True,
                            )
                        else:
                            equipment_frames[eq_id] = group
        return equipment_frames

    def _annotate(self, df: pd.DataFrame, category: str, date: str,
                  default_equipment: str) -> pd.DataFrame:
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if "equipment_id" not in df.columns:
            df["equipment_id"] = default_equipment
        if "system_id" not in df.columns:
            df["system_id"] = category
        df["category"] = category
        df["date"] = date
        df["year"] = int(date.split("-")[0])
        return df

    def get_hierarchical_structure(self) -> Dict[str, List[str]]:
        hierarchy: Dict[str, List[str]] = {}
        for category in self.categories:
            for date in self._discover_dates(category):
                day_dir = self.base_path / category / date
                for csv_file in day_dir.glob("*.csv"):
                    df = self._parse_csv(csv_file)
                    if df is None:
                        continue
                    eq_col = ("equipment_id" if "equipment_id" in df.columns
                              else None)
                    sys_col = ("system_id" if "system_id" in df.columns
                               else None)
                    if sys_col and eq_col:
                        for sys_id, group in df.groupby(sys_col):
                            eqs = set(hierarchy.get(sys_id, []))
                            eqs.update(group[eq_col].unique().tolist())
                            hierarchy[sys_id] = sorted(eqs)
        return hierarchy


class CSVSerializer:
    """Round-trip CSV serialization for time-series DataFrames."""

    @staticmethod
    def serialize(df: pd.DataFrame) -> str:
        return df.to_csv(index=False, float_format="%.17g")

    @staticmethod
    def deserialize(csv_text: str) -> pd.DataFrame:
        return pd.read_csv(
            StringIO(csv_text),
            float_precision="round_trip",
        )
