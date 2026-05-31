from __future__ import annotations

from datetime import datetime

from airflow import Dataset
from airflow import DAG
from airflow.operators.bash import BashOperator

bronze_dataset = Dataset("file:///opt/airflow/data/bronze")
silver_dataset = Dataset("file:///opt/airflow/data/silver/trips_clean.parquet")
gold_clustered_dataset = Dataset("file:///opt/airflow/data/gold/trips_clustered.parquet")
gold_profiles_dataset = Dataset("file:///opt/airflow/data/gold/cluster_profiles.parquet")
gold_summary_dataset = Dataset("file:///opt/airflow/data/gold/kmeans_summary.json")

with DAG(
    dag_id="london_bike_clustering_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["bike", "clustering", "kmeans"],
) as dag:
    ingest = BashOperator(
        task_id="ingest_kaggle",
        bash_command="python /opt/airflow/jobs/ingest_kaggle.py",
        outlets=[bronze_dataset],
    )

    bronze_to_silver = BashOperator(
        task_id="bronze_to_silver",
        bash_command="python /opt/airflow/jobs/bronze_to_silver.py",
        inlets=[bronze_dataset],
        outlets=[silver_dataset],
    )

    silver_to_gold = BashOperator(
        task_id="silver_to_gold_kmeans",
        bash_command="python /opt/airflow/jobs/silver_to_gold_kmeans.py",
        inlets=[silver_dataset],
        outlets=[gold_clustered_dataset, gold_profiles_dataset, gold_summary_dataset],
    )

    ingest >> bronze_to_silver >> silver_to_gold
