from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class HistoryReference:
    def __init__(self, window_minutes: int = 15, history_days: int = 7):
        self.window_minutes = window_minutes
        self.history_days = history_days
        self._cache: Dict[str, pd.DataFrame] = {}

    def build_history_profile(
        self, df: pd.DataFrame, sensor_id: Optional[str] = None
    ) -> pd.DataFrame:
        if df.empty or "timestamp" not in df.columns:
            return pd.DataFrame()

        work_df = df.copy()
        work_df["time_of_day"] = work_df["timestamp"].dt.time
        work_df["day_of_week"] = work_df["timestamp"].dt.dayofweek

        profile_rows = []
        for day in range(7):
            day_df = work_df[work_df["day_of_week"] == day]
            if day_df.empty:
                continue
            for hour in range(24):
                for minute in range(0, 60, self.window_minutes):
                    mask = (day_df["timestamp"].dt.hour == hour) & (
                        day_df["timestamp"].dt.minute >= minute
                    ) & (day_df["timestamp"].dt.minute < minute + self.window_minutes)
                    window_df = day_df[mask]
                    if len(window_df) < 3:
                        continue

                    pressure_vals = window_df["pressure"].dropna().values
                    temperature_vals = window_df["temperature"].dropna().values

                    if len(pressure_vals) >= 3:
                        pressure_mean = float(np.mean(pressure_vals))
                        pressure_std = float(np.std(pressure_vals, ddof=1))
                    else:
                        pressure_mean = np.nan
                        pressure_std = np.nan

                    if len(temperature_vals) >= 3:
                        temperature_mean = float(np.mean(temperature_vals))
                        temperature_std = float(np.std(temperature_vals, ddof=1))
                    else:
                        temperature_mean = np.nan
                        temperature_std = np.nan

                    profile_rows.append(
                        {
                            "day_of_week": day,
                            "hour": hour,
                            "minute_start": minute,
                            "window_minutes": self.window_minutes,
                            "sample_count": len(window_df),
                            "pressure_mean": pressure_mean,
                            "pressure_std": pressure_std,
                            "temperature_mean": temperature_mean,
                            "temperature_std": temperature_std,
                        }
                    )

        profile = pd.DataFrame(profile_rows)
        if sensor_id is not None:
            self._cache[sensor_id] = profile
        return profile

    def _lookup_profile(
        self, profile: pd.DataFrame, timestamp: pd.Timestamp
    ) -> Optional[pd.Series]:
        if profile.empty:
            return None

        day = timestamp.dayofweek
        hour = timestamp.hour
        minute = timestamp.minute

        minute_start = (minute // self.window_minutes) * self.window_minutes

        match = profile[
            (profile["day_of_week"] == day)
            & (profile["hour"] == hour)
            & (profile["minute_start"] == minute_start)
        ]
        if match.empty:
            nearest = profile[
                (profile["day_of_week"] == day) & (profile["hour"] == hour)
            ]
            if not nearest.empty:
                return nearest.iloc[0]
            return None
        return match.iloc[0]

    def get_history_reference(
        self,
        timestamps: pd.Series,
        profile: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        pressure_ref = np.full(len(timestamps), np.nan)
        temperature_ref = np.full(len(timestamps), np.nan)

        if profile.empty:
            return pressure_ref, temperature_ref

        for i, ts in enumerate(timestamps.values):
            entry = self._lookup_profile(profile, pd.Timestamp(ts))
            if entry is None:
                continue
            if not pd.isna(entry["pressure_mean"]):
                pressure_ref[i] = entry["pressure_mean"]
            if not pd.isna(entry["temperature_mean"]):
                temperature_ref[i] = entry["temperature_mean"]

        return pressure_ref, temperature_ref

    def get_dynamic_weight(
        self,
        current_value: Optional[float],
        history_mean: float,
        history_std: float,
        deviation_weight: float = 0.8,
        history_weight: float = 0.2,
    ) -> Tuple[float, float]:
        if pd.isna(current_value) or pd.isna(history_mean) or history_std <= 0:
            return 1.0, 0.0

        z_score = abs(current_value - history_mean) / max(history_std, 1e-6)
        if z_score < 1.0:
            adj_dev_weight = 0.9
            adj_hist_weight = 0.1
        elif z_score < 2.0:
            adj_dev_weight = 0.7
            adj_hist_weight = 0.3
        elif z_score < 3.0:
            adj_dev_weight = 0.4
            adj_hist_weight = 0.6
        else:
            adj_dev_weight = 0.1
            adj_hist_weight = 0.9

        total = adj_dev_weight + adj_hist_weight
        return adj_dev_weight / total, adj_hist_weight / total

    def invalidate_cache(self, sensor_id: Optional[str] = None):
        if sensor_id is not None:
            self._cache.pop(sensor_id, None)
        else:
            self._cache.clear()
