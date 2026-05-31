from __future__ import annotations

import os
import subprocess
import tempfile
import zipfile
from pathlib import Path


def validate_kaggle_credentials() -> str:
    env_token = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if env_token:
        return "env:KAGGLE_API_TOKEN"

    raise RuntimeError("Kaggle credentials not found. Set `KAGGLE_API_TOKEN` in environment.")


def run() -> None:
    dataset = os.getenv("KAGGLE_DATASET", "kalacheva/london-bike-share-usage-dataset")
    out_dir = Path("/opt/airflow/data/bronze")
    out_dir.mkdir(parents=True, exist_ok=True)

    credential_source = validate_kaggle_credentials()
    with tempfile.TemporaryDirectory(prefix="kaggle_dl_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cmd = [
            "kaggle",
            "datasets",
            "download",
            "-d",
            dataset,
            "-p",
            str(tmp_path),
            "--force",
        ]
        print("Running:", " ".join(cmd))
        print(f"Using Kaggle credentials from: {credential_source}")
        subprocess.run(cmd, check=True)

        zip_files = sorted(tmp_path.glob("*.zip"))
        if not zip_files:
            raise RuntimeError("Kaggle download did not produce a zip archive.")

        for archive in zip_files:
            with zipfile.ZipFile(archive, "r") as zf:
                zf.extractall(out_dir)

    csv_files = list(out_dir.rglob("*.csv"))
    if not csv_files:
        raise RuntimeError("No CSV files were downloaded. Check dataset access and credentials.")

    print(f"Downloaded {len(csv_files)} CSV file(s) to {out_dir}")


if __name__ == "__main__":
    run()
