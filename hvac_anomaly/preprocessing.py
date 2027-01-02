"""Time Series Preprocessor: interpolation, normalization, feature engineering."""
import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TimeSeriesPreprocessor:

    def __init__(self, interpolation_method: str = "linear",
                 rolling_window: int = 12,
                 normalization: str = "zscore"):
        self.interpolation_method = interpolation_method
        self.rolling_window = rolling_window
        self.normalization = normalization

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
        method = getattr(self, "normalization", "zscore")
        if method == "zscore":
            fn = self._zscore
        elif method == "minmax":
            fn = self._minmax
        elif method == "robust":
            fn = self._robust
        elif method == "none":
            fn = self._identity
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        df["normalized_value"] = (
            df.groupby("equipment_id")["value"].transform(fn)
        )
        return df

    @staticmethod
    def _zscore(s: pd.Series) -> pd.Series:
        std = s.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - s.mean()) / std

    @staticmethod
    def _minmax(s: pd.Series) -> pd.Series:
        lo, hi = s.min(), s.max()
        if (hi - lo) < 1e-12 or np.isnan(hi - lo):
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - lo) / (hi - lo)

    @staticmethod
    def _robust(s: pd.Series) -> pd.Series:
        median = s.median()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr < 1e-12 or np.isnan(iqr):
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - median) / iqr

    @staticmethod
    def _identity(s: pd.Series) -> pd.Series:
        return s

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
