import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class DataProvider:
    def __init__(self, data_dir: str, max_workers: int = 8):
        self.data_dir = data_dir
        self.max_workers = max_workers
        self._cache: Optional[Dict[str, pd.DataFrame]] = None

    def _read_single_csv(self, filepath: str) -> Optional[pd.DataFrame]:
        try:
            df = pd.read_csv(filepath, parse_dates=["timestamp"])
            df["sensor_id"] = df["sensor_id"].astype(str)
            df["pressure"] = pd.to_numeric(df["pressure"], errors="coerce")
            df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
            df.sort_values("timestamp", inplace=True)
            df.reset_index(drop=True, inplace=True)
            return df
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            return None

    def load_all(self) -> Dict[str, pd.DataFrame]:
        if self._cache is not None:
            return self._cache

        csv_files = sorted(
            [
                os.path.join(self.data_dir, f)
                for f in os.listdir(self.data_dir)
                if f.endswith(".csv")
            ]
        )

        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")

        results: Dict[str, pd.DataFrame] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_file = {
                executor.submit(self._read_single_csv, fp): fp for fp in csv_files
            }
            for future in as_completed(future_to_file):
                fp = future_to_file[future]
                df = future.result()
                if df is not None and not df.empty:
                    sensor_id = df["sensor_id"].iloc[0]
                    results[sensor_id] = df

        self._cache = results
        return results

    def get_sensor(self, sensor_id: str) -> Optional[pd.DataFrame]:
        all_data = self.load_all()
        return all_data.get(sensor_id)

    def get_merged_matrix(self) -> pd.DataFrame:
        all_data = self.load_all()
        frames = []
        for sensor_id, df in all_data.items():
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        merged = pd.concat(frames, ignore_index=True)
        merged.sort_values(["sensor_id", "timestamp"], inplace=True)
        merged.reset_index(drop=True, inplace=True)
        return merged

    def get_timestamp_range(self) -> Dict[str, object]:
        all_data = self.load_all()
        all_timestamps = pd.concat([df["timestamp"] for df in all_data.values()])
        return {
            "min": all_timestamps.min().isoformat(),
            "max": all_timestamps.max().isoformat(),
            "count": int(len(all_timestamps)),
        }

    def get_missing_stats(self) -> Dict[str, Dict[str, int]]:
        all_data = self.load_all()
        stats = {}
        for sensor_id, df in all_data.items():
            total = len(df)
            pressure_missing = int(df["pressure"].isna().sum())
            temperature_missing = int(df["temperature"].isna().sum())
            stats[sensor_id] = {
                "total_records": total,
                "pressure_missing": pressure_missing,
                "temperature_missing": temperature_missing,
            }
        return stats

    def invalidate_cache(self):
        self._cache = None
