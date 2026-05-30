import os
import csv
import random
from datetime import datetime, timedelta

import numpy as np


def _generate_sensor_csv(
    filepath: str,
    sensor_id: str,
    start_time: datetime,
    hours: int = 24,
    interval_seconds: int = 60,
    missing_ratio: float = 0.15,
    outlier_ratio: float = 0.03,
):
    seed = hash(sensor_id) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)

    rows = []
    current_time = start_time
    end_time = start_time + timedelta(hours=hours)
    base_pressure = random.uniform(80.0, 120.0)
    base_temperature = random.uniform(20.0, 35.0)

    while current_time <= end_time:
        elapsed = (current_time - start_time).total_seconds()
        pressure = base_pressure + 5.0 * np.sin(elapsed / 3600.0) + np.random.normal(0, 1.0)
        temperature = base_temperature + 3.0 * np.cos(elapsed / 7200.0) + np.random.normal(0, 0.5)

        pressure_val = None
        temperature_val = None

        if random.random() > missing_ratio:
            pressure_val = round(pressure, 4)

        if random.random() > missing_ratio:
            temperature_val = round(temperature, 4)

        if pressure_val is not None and random.random() < outlier_ratio:
            pressure_val = round(pressure_val * random.uniform(1.5, 3.0), 4)

        if temperature_val is not None and random.random() < outlier_ratio:
            temperature_val = round(temperature_val + random.uniform(20.0, 50.0), 4)

        rows.append(
            [
                current_time.strftime("%Y-%m-%d %H:%M:%S"),
                sensor_id,
                pressure_val if pressure_val is not None else "",
                temperature_val if temperature_val is not None else "",
            ]
        )

        current_time += timedelta(seconds=interval_seconds)

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "sensor_id", "pressure", "temperature"])
        writer.writerows(rows)


def generate_all(data_dir: str, num_sensors: int = 200, hours: int = 24):
    os.makedirs(data_dir, exist_ok=True)
    start_time = datetime(2025, 1, 15, 0, 0, 0)

    for i in range(num_sensors):
        sensor_id = f"SENSOR_{i + 1:04d}"
        filepath = os.path.join(data_dir, f"{sensor_id}.csv")
        _generate_sensor_csv(filepath, sensor_id, start_time, hours=hours)

    print(f"Generated {num_sensors} CSV files in {data_dir}")


if __name__ == "__main__":
    generate_all(os.path.join(os.path.dirname(__file__), "csv"), num_sensors=200)
