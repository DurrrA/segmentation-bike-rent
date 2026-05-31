from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def to_snake_case(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def run() -> None:
    bronze_dir = Path("/opt/airflow/data/bronze")
    silver_dir = Path("/opt/airflow/data/silver")
    silver_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(bronze_dir.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError("No CSV files found in bronze layer. Run ingest first.")

    frames = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        df.columns = [to_snake_case(c) for c in df.columns]
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    if "number" in data.columns:
        data = data.drop_duplicates(subset=["number"])
    else:
        data = data.drop_duplicates()

    for col in ["start_date", "end_date"]:
        if col in data.columns:
            data[col] = pd.to_datetime(data[col], errors="coerce", utc=True)

    if "total_duration_ms" in data.columns:
        data["trip_duration_min"] = pd.to_numeric(data["total_duration_ms"], errors="coerce") / 60000.0
    elif "start_date" in data.columns and "end_date" in data.columns:
        data["trip_duration_min"] = (data["end_date"] - data["start_date"]).dt.total_seconds() / 60.0

    if "trip_duration_min" in data.columns:
        data = data[data["trip_duration_min"].notna()]
        data = data[data["trip_duration_min"] > 0]

    out_file = silver_dir / "trips_clean.parquet"
    data.to_parquet(out_file, index=False)
    print(f"Silver dataset written to {out_file} with {len(data)} rows")


if __name__ == "__main__":
    run()
