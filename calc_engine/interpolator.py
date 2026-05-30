from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import lagrange

_GAP_FACTOR = 3.0
_MAX_CHUNK_ROWS = 5000
_MIN_VALID_FOR_INTERP = 2


class InterpolationMethod(str, Enum):
    LINEAR = "linear"
    LAGRANGE = "lagrange"
    WEIGHTED = "weighted"


class Interpolator:
    def __init__(
        self,
        lagrange_window: int = 5,
        max_chunk_rows: int = _MAX_CHUNK_ROWS,
        history_weight: float = 0.3,
    ):
        self.lagrange_window = lagrange_window
        self.max_chunk_rows = max_chunk_rows
        self.history_weight = history_weight

    @staticmethod
    def _validate_series(timestamps: pd.Series, values: pd.Series) -> None:
        if len(timestamps) == 0 or len(values) == 0:
            raise ValueError("Empty series: cannot interpolate")
        if len(timestamps) != len(values):
            raise ValueError(
                f"Length mismatch: timestamps={len(timestamps)}, values={len(values)}"
            )

    @staticmethod
    def _detect_gap_boundaries(
        timestamps: pd.Series, gap_factor: float = _GAP_FACTOR
    ) -> List[int]:
        numeric_ts = timestamps.astype(np.int64).values
        if len(numeric_ts) < 2:
            return []
        diffs = np.diff(numeric_ts)
        median_diff = np.median(diffs[diffs > 0]) if np.any(diffs > 0) else 0
        if median_diff == 0:
            return []
        gap_threshold = median_diff * gap_factor
        gap_positions = np.where(diffs > gap_threshold)[0] + 1
        return [0] + gap_positions.tolist() + [len(timestamps)]

    def _chunk_series(
        self, timestamps: pd.Series, values: pd.Series
    ) -> List[Tuple[pd.Series, pd.Series]]:
        boundaries = self._detect_gap_boundaries(timestamps)
        if len(boundaries) <= 2 and len(timestamps) <= self.max_chunk_rows:
            return [(timestamps, values)]

        chunks = []
        if len(boundaries) <= 2:
            boundaries = [0]
            n = len(timestamps)
            for start in range(0, n, self.max_chunk_rows):
                boundaries.append(min(start + self.max_chunk_rows, n))
            if boundaries[-1] != n:
                boundaries.append(n)

        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            if start >= end:
                continue
            ts_chunk = timestamps.iloc[start:end].reset_index(drop=True)
            val_chunk = values.iloc[start:end].reset_index(drop=True)
            chunks.append((ts_chunk, val_chunk))
        return chunks

    def interpolate_series(
        self,
        timestamps: pd.Series,
        values: pd.Series,
        method: InterpolationMethod = InterpolationMethod.LINEAR,
        history_profile: Optional[pd.DataFrame] = None,
        column_name: str = "pressure",
    ) -> pd.Series:
        self._validate_series(timestamps, values)

        chunks = self._chunk_series(timestamps, values)
        if len(chunks) == 1:
            return self._interpolate_single(
                chunks[0][0], chunks[0][1], method, history_profile, column_name
            )

        result_parts = []
        for ts_chunk, val_chunk in chunks:
            interpolated = self._interpolate_single(
                ts_chunk, val_chunk, method, history_profile, column_name
            )
            result_parts.append(interpolated)

        return pd.concat(result_parts, ignore_index=True)

    def _interpolate_single(
        self,
        timestamps: pd.Series,
        values: pd.Series,
        method: InterpolationMethod,
        history_profile: Optional[pd.DataFrame] = None,
        column_name: str = "pressure",
    ) -> pd.Series:
        if method == InterpolationMethod.LINEAR:
            return self._linear_interpolate(timestamps, values)
        elif method == InterpolationMethod.LAGRANGE:
            return self._lagrange_interpolate(timestamps, values)
        elif method == InterpolationMethod.WEIGHTED:
            return self._weighted_interpolate(
                timestamps, values, history_profile, column_name
            )
        else:
            raise ValueError(f"Unsupported interpolation method: {method}")

    def _linear_interpolate(
        self, timestamps: pd.Series, values: pd.Series
    ) -> pd.Series:
        valid_mask = values.notna()
        if valid_mask.sum() < _MIN_VALID_FOR_INTERP:
            return values.copy()

        numeric_ts = timestamps.astype(np.int64)
        valid_ts = numeric_ts[valid_mask].values
        valid_vals = values[valid_mask].values.astype(np.float64)

        all_ts = numeric_ts.values
        interpolated = np.interp(all_ts, valid_ts, valid_vals)

        result = values.copy()
        result[:] = interpolated
        return result

    def _lagrange_interpolate(
        self, timestamps: pd.Series, values: pd.Series
    ) -> pd.Series:
        result = values.copy()
        valid_mask = values.notna()
        missing_mask = values.isna()

        if valid_mask.sum() < _MIN_VALID_FOR_INTERP:
            return result

        if missing_mask.sum() == 0:
            return result

        numeric_ts = timestamps.astype(np.int64).values
        valid_indices = np.where(valid_mask.values)[0]
        missing_indices = np.where(missing_mask.values)[0]

        valid_ts = numeric_ts[valid_indices]
        valid_vals = values.values[valid_indices].astype(np.float64)
        valid_mean = float(np.nanmean(valid_vals))
        valid_std = float(np.nanstd(valid_vals, ddof=1)) if len(valid_vals) > 1 else 1.0
        if valid_std <= 0:
            valid_std = 1.0
        safe_min = float(np.nanmin(valid_vals)) - 5.0 * valid_std
        safe_max = float(np.nanmax(valid_vals)) + 5.0 * valid_std

        window_size = min(self.lagrange_window, len(valid_ts))

        for idx in missing_indices:
            if idx >= len(result):
                continue
            target_t = numeric_ts[idx]
            window_indices = self._select_window(
                target_t, valid_ts, valid_vals, window_size
            )
            if len(window_indices) < _MIN_VALID_FOR_INTERP:
                continue

            wt = valid_ts[window_indices]
            wv = valid_vals[window_indices]

            val = np.nan
            try:
                poly = lagrange(wt, wv)
                val = float(poly(target_t))
                if not np.isfinite(val) or val < safe_min or val > safe_max:
                    val = np.nan
            except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError):
                val = np.nan

            if not np.isfinite(val):
                valid_pos = np.searchsorted(valid_ts, target_t)
                if valid_pos == 0:
                    val = float(valid_vals[0])
                elif valid_pos >= len(valid_vals):
                    val = float(valid_vals[-1])
                else:
                    t_left = valid_ts[valid_pos - 1]
                    t_right = valid_ts[valid_pos]
                    if t_right == t_left:
                        val = float(valid_vals[valid_pos])
                    else:
                        alpha = (target_t - t_left) / (t_right - t_left)
                        val = float(
                            valid_vals[valid_pos - 1] * (1 - alpha)
                            + valid_vals[valid_pos] * alpha
                        )

            if np.isfinite(val):
                result.iloc[idx] = val

        return result

    def _weighted_interpolate(
        self,
        timestamps: pd.Series,
        values: pd.Series,
        history_profile: Optional[pd.DataFrame],
        column_name: str,
    ) -> pd.Series:
        result = values.copy()
        valid_mask = values.notna()
        missing_mask = values.isna()

        if valid_mask.sum() < _MIN_VALID_FOR_INTERP:
            return result

        if missing_mask.sum() == 0:
            return result

        numeric_ts = timestamps.astype(np.int64).values
        valid_indices = np.where(valid_mask.values)[0]
        missing_indices = np.where(missing_mask.values)[0]

        valid_ts = numeric_ts[valid_indices]
        valid_vals = values.values[valid_indices].astype(np.float64)
        valid_min = float(np.nanmin(valid_vals))
        valid_max = float(np.nanmax(valid_vals))
        valid_mean = float(np.nanmean(valid_vals))
        valid_std = float(np.nanstd(valid_vals, ddof=1)) if len(valid_vals) > 1 else 1.0
        if valid_std <= 0:
            valid_std = 1.0
        safe_min = valid_min - 5.0 * valid_std
        safe_max = valid_max + 5.0 * valid_std

        history_vals = self._extract_history_values(timestamps, history_profile, column_name)
        window_size = min(self.lagrange_window, len(valid_ts))

        for idx in missing_indices:
            if idx >= len(result):
                continue
            target_t = numeric_ts[idx]
            window_indices = self._select_window(
                target_t, valid_ts, valid_vals, window_size
            )
            if len(window_indices) < _MIN_VALID_FOR_INTERP:
                continue

            wt = valid_ts[window_indices]
            wv = valid_vals[window_indices]

            interp_val = np.nan
            try:
                poly = lagrange(wt, wv)
                interp_val = float(poly(target_t))
                if not np.isfinite(interp_val) or interp_val < safe_min or interp_val > safe_max:
                    interp_val = np.nan
            except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError):
                interp_val = np.nan

            if not np.isfinite(interp_val):
                valid_pos = np.searchsorted(valid_ts, target_t)
                if valid_pos == 0:
                    interp_val = float(valid_vals[0])
                elif valid_pos >= len(valid_vals):
                    interp_val = float(valid_vals[-1])
                else:
                    t_left = valid_ts[valid_pos - 1]
                    t_right = valid_ts[valid_pos]
                    if t_right == t_left:
                        interp_val = float(valid_vals[valid_pos])
                    else:
                        alpha = (target_t - t_left) / (t_right - t_left)
                        interp_val = float(
                            valid_vals[valid_pos - 1] * (1 - alpha)
                            + valid_vals[valid_pos] * alpha
                        )

            if not np.isfinite(interp_val):
                interp_val = valid_mean

            hist_val = history_vals[idx] if idx < len(history_vals) else np.nan
            dev_weight, hist_weight = self._calc_dynamic_weights(
                interp_val, hist_val, valid_vals
            )

            if np.isfinite(hist_val) and hist_weight > 0:
                final_val = interp_val * dev_weight + hist_val * hist_weight
            else:
                final_val = interp_val

            if np.isfinite(final_val):
                result.iloc[idx] = final_val

        return result

    @staticmethod
    def _extract_history_values(
        timestamps: pd.Series,
        history_profile: Optional[pd.DataFrame],
        column_name: str,
    ) -> np.ndarray:
        result = np.full(len(timestamps), np.nan)
        if history_profile is None or history_profile.empty:
            return result

        mean_col = f"{column_name}_mean"
        if mean_col not in history_profile.columns:
            return result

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
            if not match.empty and not pd.isna(match.iloc[0][mean_col]):
                result[i] = float(match.iloc[0][mean_col])
            else:
                nearest = history_profile[
                    (history_profile["day_of_week"] == day)
                    & (history_profile["hour"] == hour)
                ]
                if not nearest.empty and not pd.isna(nearest.iloc[0][mean_col]):
                    result[i] = float(nearest.iloc[0][mean_col])
        return result

    def _calc_dynamic_weights(
        self,
        current_val: float,
        history_val: float,
        valid_values: np.ndarray,
    ) -> Tuple[float, float]:
        if not np.isfinite(current_val) or not np.isfinite(history_val):
            return 1.0, 0.0

        valid_std = np.std(valid_values, ddof=1) if len(valid_values) > 1 else 1.0
        if valid_std <= 0:
            valid_std = 1.0

        deviation = abs(current_val - history_val) / valid_std

        if deviation < 0.5:
            dev_w = 0.8
            hist_w = 0.2
        elif deviation < 1.0:
            dev_w = 0.7
            hist_w = 0.3
        elif deviation < 2.0:
            dev_w = 0.5
            hist_w = 0.5
        elif deviation < 3.0:
            dev_w = 0.3
            hist_w = 0.7
        else:
            dev_w = 0.1
            hist_w = 0.9

        total = dev_w + hist_w
        return dev_w / total, hist_w / total

    @staticmethod
    def _select_window(
        target: float,
        valid_ts: np.ndarray,
        valid_vals: np.ndarray,
        window_size: int,
    ) -> List[int]:
        n = len(valid_ts)
        if n == 0:
            return []
        window_size = min(window_size, n)
        distances = np.abs(valid_ts - target)
        sorted_indices = np.argsort(distances)
        selected = sorted(sorted_indices[:window_size].tolist())
        return [i for i in selected if 0 <= i < n]

    def interpolate_dataframe(
        self,
        df: pd.DataFrame,
        columns: List[str],
        method: InterpolationMethod = InterpolationMethod.LINEAR,
        group_by: Optional[str] = "sensor_id",
        history_profiles: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> pd.DataFrame:
        if df.empty:
            return df.copy()

        result = df.copy()

        if group_by and group_by in result.columns:
            for sensor_id, group_idx in result.groupby(group_by).groups.items():
                profile = (
                    history_profiles.get(sensor_id)
                    if history_profiles
                    else None
                )
                for col in columns:
                    if col not in result.columns:
                        continue
                    ts = result.loc[group_idx, "timestamp"].reset_index(drop=True)
                    vals = result.loc[group_idx, col].reset_index(drop=True)
                    if len(ts) == 0:
                        continue
                    try:
                        interpolated = self.interpolate_series(
                            ts, vals, method, profile, col
                        )
                        result.loc[group_idx, col] = interpolated.values
                    except (ValueError, IndexError):
                        continue
        else:
            profile = None
            if history_profiles:
                if "default" in history_profiles:
                    profile = history_profiles["default"]
                elif len(history_profiles) == 1:
                    profile = next(iter(history_profiles.values()))
            for col in columns:
                if col not in result.columns:
                    continue
                ts = result["timestamp"].reset_index(drop=True)
                vals = result[col].reset_index(drop=True)
                if len(ts) == 0:
                    continue
                try:
                    interpolated = self.interpolate_series(
                        ts, vals, method, profile, col
                    )
                    result[col] = interpolated.values
                except (ValueError, IndexError):
                    continue

        return result
