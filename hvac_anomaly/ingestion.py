"""Data Ingestion Engine — recursive CSV discovery, wide→long melt, serializers."""
import logging
import re
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

_DATE_PATTERN = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_COMPACT_DATE_PATTERN = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_EMBEDDED_DATE_PATTERN = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_YEAR_PATTERN = re.compile(r"^(19|20)\d{2}$")
_MONTH_PATTERN = re.compile(r"^(0[1-9]|1[0-2])$")
_DAY_PATTERN = re.compile(r"^(0[1-9]|[12]\d|3[01])$")
_GENERIC_STEMS = {"data", "output", "readings", "values",
                  "sensor", "sensors", "log", "series"}

# ── Timestamp column aliases (order matters: first match wins) ─────────
TIMESTAMP_ALIASES = (
    "記錄時間", "記錄時間戳", "時間", "時間戳",
    "Time", "Timestamp", "Datetime", "DateTime",
    "Date_Time", "Date/Time", "record_time",
)

# Columns that are never sensor value columns. NOTE: "value" is intentionally
# NOT in this set — CSVs with a column literally named "value" must have it
# detected as the sensor value column.
_METADATA_COLS = {
    "timestamp", "equipment_id", "system_id", "category",
    "date", "year", "source_file", "sensor",
}


def _normalize_date(text: str) -> Optional[str]:
    m = _DATE_PATTERN.match(text)
    if m:
        return text
    m = _COMPACT_DATE_PATTERN.match(text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = _EMBEDDED_DATE_PATTERN.search(text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def _strip_date(text: str) -> str:
    return _EMBEDDED_DATE_PATTERN.sub("", text).strip("-_ ")


class DataIngestionEngine:
    """Recursively discovers CSV files and annotates time-series data."""

    def __init__(self, base_path: str, categories: List[str]):
        self.base_path = Path(base_path)
        self.categories = list(categories)

    # ---- discovery ----------------------------------------------------

    def _all_csv_files(self) -> List[Path]:
        if not self.base_path.exists():
            logger.warning("Data directory missing: %s", self.base_path)
            return []
        return sorted(self.base_path.rglob("*.csv"))

    def _relative_parts(self, path: Path) -> tuple:
        try:
            return path.relative_to(self.base_path).parts
        except ValueError:
            return path.parts

    def _category_of(self, path: Path) -> Optional[str]:
        for part in self._relative_parts(path):
            if part in self.categories:
                return part
        return None

    def _date_of(self, path: Path) -> Optional[str]:
        rel = self._relative_parts(path)
        for part in reversed(rel[:-1]):
            d = _normalize_date(part)
            if d:
                return d
        d = _normalize_date(path.stem)
        if d:
            return d
        n = len(rel)
        for i in range(n - 3, -1, -1):
            y, m, dd = rel[i], rel[i + 1], rel[i + 2]
            if (_YEAR_PATTERN.match(y) and _MONTH_PATTERN.match(m)
                    and _DAY_PATTERN.match(dd)):
                return f"{y}-{m}-{dd}"
        return None

    def _system_of(self, path: Path, df: Optional[pd.DataFrame] = None) -> str:
        if df is not None and "system_id" in df.columns \
                and df["system_id"].notna().any():
            return str(df["system_id"].dropna().iloc[0])
        rel = self._relative_parts(path)
        candidates: List[str] = []
        for p in reversed(rel[:-1]):
            if p in self.categories:
                continue
            if (_YEAR_PATTERN.match(p) or _MONTH_PATTERN.match(p)
                    or _DAY_PATTERN.match(p)):
                continue
            stripped = _strip_date(p)
            if stripped:
                candidates.append(stripped)
        if path.stem.lower() in _GENERIC_STEMS and len(candidates) >= 2:
            return candidates[1]
        return candidates[0] if candidates else (self._category_of(path) or "UNKNOWN")

    # ---- parsing ------------------------------------------------------

    def _parse_csv(self, file_path: Path) -> Optional[pd.DataFrame]:
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            logger.error("Failed to parse CSV %s: %s", file_path, exc)
            return None
        if df.empty:
            logger.warning("Empty CSV: %s", file_path)
            return None

        # Rename timestamp alias → "timestamp"
        if "timestamp" not in df.columns:
            for alias in TIMESTAMP_ALIASES:
                if alias in df.columns:
                    df = df.rename(columns={alias: "timestamp"})
                    break

        # Fallback: unnamed index column written by pandas
        if "timestamp" not in df.columns and len(df.columns):
            first = df.columns[0]
            if first in ("", "Unnamed: 0"):
                df = df.rename(columns={first: "timestamp"})

        if "timestamp" not in df.columns:
            logger.warning(
                "CSV has no timestamp column: %s (columns: %s)",
                file_path, list(df.columns)[:5])
            return None
        return df

    def validate_csv_structure(self, file_path: str) -> bool:
        return self._parse_csv(Path(file_path)) is not None

    # ---- ingestion ----------------------------------------------------

    def ingest_data(self, start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        equipment_frames: Dict[str, pd.DataFrame] = {}
        for csv_file in self._all_csv_files():
            category = self._category_of(csv_file)
            if category is None:
                continue
            date = self._date_of(csv_file)
            if date is None or not (start_date <= date <= end_date):
                continue
            df = self._parse_csv(csv_file)
            if df is None:
                continue
            long_df = self._annotate(df, category, date, csv_file)
            if long_df is None or long_df.empty:
                continue
            for eq_id, group in long_df.groupby("equipment_id"):
                if eq_id in equipment_frames:
                    equipment_frames[eq_id] = pd.concat(
                        [equipment_frames[eq_id], group], ignore_index=True)
                else:
                    equipment_frames[eq_id] = group
        return equipment_frames

    # ---- annotate + melt ---------------------------------------------

    def _annotate(self, df: pd.DataFrame, category: str, date: str,
                  csv_path: Path) -> Optional[pd.DataFrame]:
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce",
                                          format="mixed")
        df = df.dropna(subset=["timestamp"])
        if df.empty:
            return None

        df["category"] = category
        df["date"] = date
        df["year"] = int(date.split("-")[0])
        df["source_file"] = str(csv_path)

        system_id = self._system_of(csv_path, df)
        file_stem = csv_path.stem.lstrip("_") or csv_path.stem

        # Identify sensor (value) columns — numeric cols not in metadata set.
        value_cols: List[str] = []
        for c in df.columns:
            if c in _METADATA_COLS:
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                value_cols.append(c)

        if not value_cols:
            return None

        # ── Case 1: wide CSV with multiple sensors → melt to long ──────
        if len(value_cols) > 1:
            meta_cols = [c for c in ("timestamp", "category", "date",
                                     "year", "source_file",
                                     "equipment_id", "system_id")
                         if c in df.columns]
            melted = df.melt(
                id_vars=meta_cols,
                value_vars=value_cols,
                var_name="sensor",
                value_name="value",
            )
            if "system_id" not in melted.columns:
                melted["system_id"] = system_id
            if "equipment_id" not in melted.columns:
                melted["equipment_id"] = (
                    file_stem + "::" + melted["sensor"].astype(str))
            return melted

        # ── Case 2: single sensor column ───────────────────────────────
        if "value" not in df.columns:
            df = df.rename(columns={value_cols[0]: "value"})
        df["sensor"] = value_cols[0]
        if "system_id" not in df.columns:
            df["system_id"] = system_id
        if "equipment_id" not in df.columns:
            df["equipment_id"] = file_stem
        return df

    # ---- hierarchy ----------------------------------------------------

    def get_hierarchical_structure(self) -> Dict[str, List[str]]:
        hierarchy: Dict[str, set] = {}
        for csv_file in self._all_csv_files():
            df = self._parse_csv(csv_file)
            if df is None:
                continue
            category = self._category_of(csv_file) or "UNKNOWN"
            system_id = self._system_of(csv_file, df)
            file_stem = csv_file.stem.lstrip("_") or csv_file.stem
            eqs = (df["equipment_id"].dropna().astype(str).unique().tolist()
                   if "equipment_id" in df.columns
                   and df["equipment_id"].notna().any()
                   else [file_stem])
            hierarchy.setdefault(system_id or category, set()).update(eqs)
        return {k: sorted(v) for k, v in hierarchy.items()}

    # ---- diagnostic ---------------------------------------------------

    def diagnose(self, start_date: str = "0000-00-00",
                 end_date: str = "9999-99-99") -> List[Dict]:
        rows = []
        for csv_file in self._all_csv_files():
            d = self._date_of(csv_file)
            rows.append({
                "path": (str(csv_file.relative_to(self.base_path))
                         if csv_file.is_relative_to(self.base_path)
                         else str(csv_file)),
                "category": self._category_of(csv_file),
                "date": d,
                "in_range": bool(d and start_date <= d <= end_date),
            })
        return rows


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
