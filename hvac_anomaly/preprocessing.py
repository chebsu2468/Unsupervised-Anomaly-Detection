"""Time Series Preprocessor: interpolation, normalization, feature engineering."""
import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TimeSeriesPreprocessor:

    def __init__(self, interpolation_method: str = "linear",
                 rolling_window: int = 12):
        self.interpolation_method = interpolation_method
        self.rolling_window = rolling_window

    def preprocess(self, raw_data: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_sorted(raw_data.copy())
        df = self._handle_missing(df)
        df = self.normalize(df)
        df = self.engineer_features(df)
        df = self._flag_dead_sensors(df)
        return df

    # ---- internal helpers ---------------------------------------------

    @staticmethod
    def _ensure_sorted(df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp" in df.columns and "equipment_id" in df.columns:
            df = df.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)
        return df

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        if "value" not in df.columns:
            return df
        df["is_interpolated"] = df["value"].isna()
        df["value"] = (
            df.groupby("equipment_id")["value"]
              .transform(lambda s: s.interpolate(
                  method=self.interpolation_method, limit_direction="both"))
        )
        return df

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if "value" not in df.columns:
            return df
        df["normalized_value"] = (
            df.groupby("equipment_id")["value"].transform(self._zscore)
        )
        return df

    @staticmethod
    def _zscore(s: pd.Series) -> pd.Series:
        std = s.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - s.mean()) / std

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "normalized_value" not in df.columns:
            return df
        grouped = df.groupby("equipment_id")["normalized_value"]
        df["rolling_mean"] = grouped.transform(
            lambda s: s.rolling(self.rolling_window, min_periods=1).mean())
        df["rolling_std"] = grouped.transform(
            lambda s: s.rolling(self.rolling_window, min_periods=1).std().fillna(0))
        if "timestamp" in df.columns:
            hours = pd.to_datetime(df["timestamp"]).dt.hour
            df["seasonal_indicator"] = np.sin(2 * np.pi * hours / 24.0)
        else:
            df["seasonal_indicator"] = 0.0
        return df

    def detect_dead_sensors(self, df: pd.DataFrame) -> List[str]:
        if "value" not in df.columns:
            return []
        dead = [eq for eq, group in df.groupby("equipment_id")
                if group["value"].nunique() <= 1]
        return dead

    def _flag_dead_sensors(self, df: pd.DataFrame) -> pd.DataFrame:
        dead = self.detect_dead_sensors(df)
        df["dead_sensor_flag"] = df["equipment_id"].isin(dead)
        return df
