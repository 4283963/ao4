import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from calc_engine import HistoryReference, Interpolator, OutlierDetector
from calc_engine.interpolator import InterpolationMethod
from data_provider import DataProvider

DATA_DIR = os.path.join(os.path.dirname(__file__), "sample_data", "csv")

app = FastAPI(
    title="Factory Sensor Data Calibration API",
    description="离散时序数据动态加权插值校准服务",
    version="1.2.0",
)

provider = DataProvider(DATA_DIR, max_workers=8)
outlier_detector = OutlierDetector(zscore_threshold=3.0, iqr_multiplier=1.5, use_history_weight=True)
interpolator = Interpolator(lagrange_window=5)
history_ref = HistoryReference(window_minutes=15)

_history_profile_cache: Dict[str, pd.DataFrame] = {}


def _validate_dataframe(df: pd.DataFrame, required_cols: List[str]) -> None:
    if df.empty:
        raise ValueError("DataFrame is empty: no data to process")
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _detect_timestamp_gaps(
    df: pd.DataFrame, gap_factor: float = 3.0
) -> Dict[str, object]:
    if "timestamp" not in df.columns or len(df) < 2:
        return {"gap_count": 0, "gap_boundaries": []}
    numeric_ts = df["timestamp"].astype(np.int64).values
    diffs = np.diff(numeric_ts)
    median_diff = np.median(diffs[diffs > 0]) if np.any(diffs > 0) else 0
    if median_diff == 0:
        return {"gap_count": 0, "gap_boundaries": []}
    gap_threshold = median_diff * gap_factor
    gap_positions = np.where(diffs > gap_threshold)[0]
    boundaries = []
    for pos in gap_positions:
        boundaries.append(
            {
                "after_index": int(pos + 1),
                "gap_seconds": float(diffs[pos] / 1e9),
                "expected_seconds": float(median_diff / 1e9),
            }
        )
    return {"gap_count": len(boundaries), "gap_boundaries": boundaries}


def _ensure_history_profile(sensor_id: str) -> Optional[pd.DataFrame]:
    if sensor_id in _history_profile_cache:
        return _history_profile_cache[sensor_id]
    df = provider.get_sensor(sensor_id)
    if df is None or df.empty:
        return None
    profile = history_ref.build_history_profile(df, sensor_id)
    if not profile.empty:
        _history_profile_cache[sensor_id] = profile
    return profile


class CalibrationResult(BaseModel):
    sensor_id: str
    method: str
    before: List[Dict]
    after: List[Dict]
    outlier_report: Dict[str, Dict[str, float]]
    missing_before: Dict[str, int]
    missing_after: Dict[str, int]
    gaps: Dict[str, object]
    history_baseline: Dict[str, Dict[str, float]]


class SummaryStats(BaseModel):
    total_sensors: int
    timestamp_range: Dict[str, object]
    total_records: int
    total_pressure_missing: int
    total_temperature_missing: int


@app.on_event("startup")
async def startup():
    csv_dir = DATA_DIR
    if not os.path.isdir(csv_dir) or not os.listdir(csv_dir):
        from sample_data.generate_samples import generate_all

        generate_all(csv_dir, num_sensors=200, hours=24)
        provider.invalidate_cache()


@app.get("/api/sensors", response_model=List[str])
async def list_sensors():
    all_data = provider.load_all()
    return sorted(all_data.keys())


@app.get("/api/summary", response_model=SummaryStats)
async def summary():
    all_data = provider.load_all()
    ts_range = provider.get_timestamp_range()
    missing_stats = provider.get_missing_stats()

    total_pressure_missing = sum(
        s["pressure_missing"] for s in missing_stats.values()
    )
    total_temperature_missing = sum(
        s["temperature_missing"] for s in missing_stats.values()
    )

    return SummaryStats(
        total_sensors=len(all_data),
        timestamp_range=ts_range,
        total_records=ts_range["count"],
        total_pressure_missing=total_pressure_missing,
        total_temperature_missing=total_temperature_missing,
    )


@app.get("/api/gaps/{sensor_id}")
async def detect_gaps(sensor_id: str, gap_factor: float = Query(3.0)):
    df = provider.get_sensor(sensor_id)
    if df is None:
        raise HTTPException(status_code=404, detail=f"Sensor {sensor_id} not found")
    return _detect_timestamp_gaps(df, gap_factor)


@app.get("/api/history/{sensor_id}")
async def get_history_profile(sensor_id: str):
    df = provider.get_sensor(sensor_id)
    if df is None:
        raise HTTPException(status_code=404, detail=f"Sensor {sensor_id} not found")
    profile = _ensure_history_profile(sensor_id)
    if profile is None or profile.empty:
        return {"sensor_id": sensor_id, "profile": None, "windows": 0}
    return {
        "sensor_id": sensor_id,
        "windows": len(profile),
        "pressure_mean": float(profile["pressure_mean"].mean()) if "pressure_mean" in profile.columns else None,
        "temperature_mean": float(profile["temperature_mean"].mean()) if "temperature_mean" in profile.columns else None,
        "profile": profile.to_dict(orient="records"),
    }


@app.get("/api/calibrate/{sensor_id}", response_model=CalibrationResult)
async def calibrate_sensor(
    sensor_id: str,
    method: InterpolationMethod = Query(
        InterpolationMethod.LINEAR, description="插值方法: linear / lagrange / weighted"
    ),
):
    df = provider.get_sensor(sensor_id)
    if df is None:
        raise HTTPException(status_code=404, detail=f"Sensor {sensor_id} not found")

    try:
        _validate_dataframe(df, ["timestamp", "pressure", "temperature"])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    gap_info = _detect_timestamp_gaps(df)

    before_records = (
        df[["timestamp", "pressure", "temperature"]]
        .astype(object)
        .where(df.notna(), None)
        .to_dict(orient="records")
    )

    missing_before = {
        "pressure": int(df["pressure"].isna().sum()),
        "temperature": int(df["temperature"].isna().sum()),
    }

    history_profile = _ensure_history_profile(sensor_id)
    history_profiles = {sensor_id: history_profile} if history_profile is not None else None

    cleaned_df, outlier_report = outlier_detector.remove_and_mark(
        df, ["pressure", "temperature"], group_by=None, history_profiles=history_profiles
    )

    interpolated_df = interpolator.interpolate_dataframe(
        cleaned_df,
        ["pressure", "temperature"],
        method=method,
        group_by=None,
        history_profiles=history_profiles,
    )

    after_records = (
        interpolated_df[["timestamp", "pressure", "temperature"]]
        .astype(object)
        .where(interpolated_df.notna(), None)
        .to_dict(orient="records")
    )

    missing_after = {
        "pressure": int(interpolated_df["pressure"].isna().sum()),
        "temperature": int(interpolated_df["temperature"].isna().sum()),
    }

    history_baseline = {}
    if history_profile is not None and not history_profile.empty:
        history_baseline = {
            "pressure": {
                "mean": float(history_profile["pressure_mean"].mean()) if "pressure_mean" in history_profile.columns else None,
                "std": float(history_profile["pressure_std"].mean()) if "pressure_std" in history_profile.columns else None,
            },
            "temperature": {
                "mean": float(history_profile["temperature_mean"].mean()) if "temperature_mean" in history_profile.columns else None,
                "std": float(history_profile["temperature_std"].mean()) if "temperature_std" in history_profile.columns else None,
            },
        }

    return CalibrationResult(
        sensor_id=sensor_id,
        method=method.value,
        before=before_records,
        after=after_records,
        outlier_report=outlier_report,
        missing_before=missing_before,
        missing_after=missing_after,
        gaps=gap_info,
        history_baseline=history_baseline,
    )


@app.get("/api/calibrate")
async def calibrate_batch(
    method: InterpolationMethod = Query(
        InterpolationMethod.LINEAR, description="插值方法: linear / lagrange / weighted"
    ),
):
    merged = provider.get_merged_matrix()

    if merged.empty:
        raise HTTPException(status_code=422, detail="No data available")

    before_summary = {
        "pressure_missing": int(merged["pressure"].isna().sum()),
        "temperature_missing": int(merged["temperature"].isna().sum()),
        "total_records": len(merged),
    }

    history_profiles = {}
    if method == InterpolationMethod.WEIGHTED:
        for sensor_id in merged["sensor_id"].unique():
            profile = _ensure_history_profile(sensor_id)
            if profile is not None and not profile.empty:
                history_profiles[sensor_id] = profile

    hp_dict = history_profiles if history_profiles else None

    cleaned_df, outlier_report = outlier_detector.remove_and_mark(
        merged, ["pressure", "temperature"], group_by="sensor_id", history_profiles=hp_dict
    )

    interpolated_df = interpolator.interpolate_dataframe(
        cleaned_df,
        ["pressure", "temperature"],
        method=method,
        group_by="sensor_id",
        history_profiles=hp_dict,
    )

    after_summary = {
        "pressure_missing": int(interpolated_df["pressure"].isna().sum()),
        "temperature_missing": int(interpolated_df["temperature"].isna().sum()),
        "total_records": len(interpolated_df),
    }

    return {
        "method": method.value,
        "before": before_summary,
        "after": after_summary,
        "outlier_report": outlier_report,
        "history_enabled": len(history_profiles) > 0,
        "history_sensors": len(history_profiles),
    }


@app.get("/api/matrix/{sensor_id}")
async def get_matrix(
    sensor_id: str,
    method: InterpolationMethod = Query(InterpolationMethod.LINEAR),
):
    df = provider.get_sensor(sensor_id)
    if df is None:
        raise HTTPException(status_code=404, detail=f"Sensor {sensor_id} not found")

    try:
        _validate_dataframe(df, ["timestamp", "pressure", "temperature"])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    before_matrix = df[["timestamp", "pressure", "temperature"]].copy()

    history_profile = _ensure_history_profile(sensor_id)
    history_profiles = {sensor_id: history_profile} if history_profile is not None else None

    cleaned_df, outlier_report = outlier_detector.remove_and_mark(
        df, ["pressure", "temperature"], group_by=None, history_profiles=history_profiles
    )
    interpolated_df = interpolator.interpolate_dataframe(
        cleaned_df,
        ["pressure", "temperature"],
        method=method,
        group_by=None,
        history_profiles=history_profiles,
    )
    after_matrix = interpolated_df[["timestamp", "pressure", "temperature"]].copy()

    def _sanitize(matrix: pd.DataFrame):
        data = []
        for row in matrix.values:
            clean_row = []
            for v in row:
                if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                    clean_row.append(None)
                elif hasattr(v, "item"):
                    clean_row.append(v.item())
                else:
                    clean_row.append(v)
            data.append(clean_row)
        return {"columns": matrix.columns.tolist(), "data": data}

    return {
        "sensor_id": sensor_id,
        "method": method.value,
        "columns": ["timestamp", "pressure", "temperature"],
        "before": _sanitize(before_matrix),
        "after": _sanitize(after_matrix),
        "outlier_report": outlier_report,
        "history_enabled": history_profile is not None and not history_profile.empty,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8099)
