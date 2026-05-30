from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_MAX_CHUNK_ROWS = 10000
_MIN_VALID_ZSCORE = 3
_MIN_VALID_IQR = 4


class OutlierDetector:
    def __init__(
        self,
        zscore_threshold: float = 3.0,
        iqr_multiplier: float = 1.5,
        max_chunk_rows: int = _MAX_CHUNK_ROWS,
        use_history_weight: bool = True,
    ):
        self.zscore_threshold = zscore_threshold
        self.iqr_multiplier = iqr_multiplier
        self.max_chunk_rows = max_chunk_rows
        self.use_history_weight = use_history_weight

    @staticmethod
    def _validate_array(values: np.ndarray) -> None:
        if values.size == 0:
            raise ValueError("Empty array: cannot detect outliers")
        if values.ndim != 1:
            raise ValueError(f"Expected 1-D array, got {values.ndim}-D")

    def detect_zscore(
        self,
        values: np.ndarray,
        threshold: Optional[float] = None,
        history_means: Optional[np.ndarray] = None,
        history_stds: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._validate_array(values)
        threshold = threshold or self.zscore_threshold
        valid_mask = ~np.isnan(values)
        result = np.zeros(len(values), dtype=bool)

        if valid_mask.sum() < _MIN_VALID_ZSCORE:
            return result

        valid_vals = values[valid_mask]

        if self.use_history_weight and history_means is not None:
            hist_valid = ~np.isnan(history_means)
            if hist_valid.sum() > 0:
                valid_mean_idx = np.where(valid_mask)[0]
                for local_idx, global_idx in enumerate(valid_mean_idx):
                    if global_idx < len(history_means) and not np.isnan(history_means[global_idx]):
                        h_mean = history_means[global_idx]
                        h_std = (
                            history_stds[global_idx]
                            if history_stds is not None
                            and global_idx < len(history_stds)
                            and not np.isnan(history_stds[global_idx])
                            else None
                        )
                        effective_std = h_std if (h_std is not None and h_std > 0) else 1.0
                        z_from_hist = abs(valid_vals[local_idx] - h_mean) / effective_std
                        if z_from_hist > threshold * 0.7:
                            result[global_idx] = True
                            continue

        std = np.std(valid_vals, ddof=1)
        if std == 0:
            return result
        mean = np.mean(valid_vals)

        z_scores = np.abs((valid_vals - mean) / std)
        outlier_valid = z_scores > threshold
        result[valid_mask] = result[valid_mask] | outlier_valid
        return result

    def detect_iqr(
        self,
        values: np.ndarray,
        multiplier: Optional[float] = None,
        history_means: Optional[np.ndarray] = None,
        history_stds: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._validate_array(values)
        multiplier = multiplier or self.iqr_multiplier
        valid_mask = ~np.isnan(values)
        result = np.zeros(len(values), dtype=bool)

        if valid_mask.sum() < _MIN_VALID_IQR:
            return result

        valid_vals = values[valid_mask]
        q1 = np.percentile(valid_vals, 25)
        q3 = np.percentile(valid_vals, 75)
        iqr = q3 - q1
        if iqr == 0:
            return result
        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        outlier_valid = (valid_vals < lower_bound) | (valid_vals > upper_bound)
        result[valid_mask] = outlier_valid

        if self.use_history_weight and history_means is not None:
            hist_valid = ~np.isnan(history_means)
            if hist_valid.sum() > 0:
                valid_idx = np.where(valid_mask)[0]
                for local_idx, global_idx in enumerate(valid_idx):
                    if global_idx >= len(history_means) or np.isnan(history_means[global_idx]):
                        continue
                    h_mean = history_means[global_idx]
                    h_std = (
                        history_stds[global_idx]
                        if history_stds is not None
                        and global_idx < len(history_stds)
                        and not np.isnan(history_stds[global_idx])
                        else iqr / 1.35
                    )
                    if h_std <= 0:
                        h_std = iqr / 1.35
                    hist_lower = h_mean - multiplier * h_std
                    hist_upper = h_mean + multiplier * h_std
                    val = valid_vals[local_idx]
                    if val < hist_lower or val > hist_upper:
                        if (val >= lower_bound and val <= upper_bound):
                            result[global_idx] = True
        return result

    def detect_combined(
        self,
        values: np.ndarray,
        history_means: Optional[np.ndarray] = None,
        history_stds: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        self._validate_array(values)
        zscore_outliers = self.detect_zscore(values, None, history_means, history_stds)
        iqr_outliers = self.detect_iqr(values, None, history_means, history_stds)
        combined = zscore_outliers | iqr_outliers

        report = {
            "zscore_count": int(zscore_outliers.sum()),
            "iqr_count": int(iqr_outliers.sum()),
            "combined_count": int(combined.sum()),
        }
        return combined, report

    def _detect_chunk_boundaries(self, total_rows: int) -> List[Tuple[int, int]]:
        if total_rows <= self.max_chunk_rows:
            return [(0, total_rows)]
        boundaries = []
        for start in range(0, total_rows, self.max_chunk_rows):
            end = min(start + self.max_chunk_rows, total_rows)
            boundaries.append((start, end))
        return boundaries

    @staticmethod
    def _extract_history_arrays(
        timestamps: pd.Series,
        history_profile: Optional[pd.DataFrame],
        column_name: str,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if history_profile is None or history_profile.empty:
            return None, None

        mean_col = f"{column_name}_mean"
        std_col = f"{column_name}_std"
        if mean_col not in history_profile.columns:
            return None, None

        means = np.full(len(timestamps), np.nan)
        stds = np.full(len(timestamps), np.nan)

        for i, ts_val in enumerate(timestamps.values):
            ts = pd.Timestamp(ts_val)
            day = ts.dayofweek
            hour = ts.hour
            minute = ts.minute
            minute_start = (minute // 15) * 15

            match = history_profile[
                (history_profile["day_of_week"] == day)
                & (history_profile["hour"] == hour)
                & (history_profile["minute_start"] == minute_start)
            ]
            if not match.empty:
                if not pd.isna(match.iloc[0][mean_col]):
                    means[i] = float(match.iloc[0][mean_col])
                if std_col in history_profile.columns and not pd.isna(match.iloc[0][std_col]):
                    stds[i] = float(match.iloc[0][std_col])
            else:
                nearest = history_profile[
                    (history_profile["day_of_week"] == day)
                    & (history_profile["hour"] == hour)
                ]
                if not nearest.empty:
                    if not pd.isna(nearest.iloc[0][mean_col]):
                        means[i] = float(nearest.iloc[0][mean_col])
                    if std_col in history_profile.columns and not pd.isna(nearest.iloc[0][std_col]):
                        stds[i] = float(nearest.iloc[0][std_col])
        return means, stds

    def remove_and_mark(
        self,
        df: pd.DataFrame,
        columns: List[str],
        group_by: Optional[str] = "sensor_id",
        history_profiles: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
        if df.empty:
            return df.copy(), {}

        result = df.copy()
        total_report: Dict[str, Dict[str, float]] = {}

        for col in columns:
            if col not in result.columns:
                continue

            col_outlier_mask = np.zeros(len(result), dtype=bool)

            if group_by and group_by in result.columns:
                for sensor_id, group_idx in result.groupby(group_by).groups.items():
                    group_values = result.loc[group_idx, col].values.astype(np.float64)
                    if group_values.size == 0:
                        continue

                    profile = (
                        history_profiles.get(sensor_id)
                        if history_profiles
                        else None
                    )
                    history_means = None
                    history_stds = None
                    if profile is not None and "timestamp" in result.columns:
                        ts_series = result.loc[group_idx, "timestamp"]
                        history_means, history_stds = self._extract_history_arrays(
                            ts_series, profile, col
                        )

                    try:
                        outlier_mask, _ = self.detect_combined(
                            group_values, history_means, history_stds
                        )
                    except (ValueError, IndexError):
                        continue
                    if len(outlier_mask) != len(group_idx):
                        continue
                    col_outlier_mask[group_idx] |= outlier_mask
            else:
                values = result[col].values.astype(np.float64)
                chunks = self._detect_chunk_boundaries(len(values))
                profile = None
                if history_profiles:
                    if "default" in history_profiles:
                        profile = history_profiles["default"]
                    elif len(history_profiles) == 1:
                        profile = next(iter(history_profiles.values()))
                history_means = None
                history_stds = None
                if profile is not None and "timestamp" in result.columns:
                    history_means, history_stds = self._extract_history_arrays(
                        result["timestamp"], profile, col
                    )

                for start, end in chunks:
                    chunk_values = values[start:end]
                    if chunk_values.size == 0:
                        continue

                    chunk_means = (
                        history_means[start:end] if history_means is not None else None
                    )
                    chunk_stds = (
                        history_stds[start:end] if history_stds is not None else None
                    )
                    try:
                        chunk_mask, _ = self.detect_combined(
                            chunk_values, chunk_means, chunk_stds
                        )
                    except (ValueError, IndexError):
                        continue
                    if len(chunk_mask) == end - start:
                        col_outlier_mask[start:end] |= chunk_mask

            outlier_count = int(col_outlier_mask.sum())
            result.loc[col_outlier_mask, col] = np.nan

            total_report[col] = {
                "outliers_removed": outlier_count,
                "outlier_ratio": round(outlier_count / max(len(result), 1), 6),
            }

        return result, total_report
