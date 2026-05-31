# Big Data Workflow Setup - London Bike Clustering

This project scaffolds workflow tools for:
- Apache Airflow (orchestration)
- Spark (distributed compute service)
- MLflow (experiment tracking)
- Kaggle dataset ingestion
- Streamlit dashboard for cluster interpretation

## Project Path
`C:\Users\varaz\Documents\project\bigdata`

## Structure
- `docker-compose.yml` : main services
- `docker/airflow/Dockerfile` : custom Airflow image with dependencies
- `dags/bike_pipeline_dag.py` : Airflow DAG
- `jobs/ingest_kaggle.py` : ingest dataset from Kaggle
- `jobs/bronze_to_silver.py` : clean + write silver layer
- `jobs/silver_to_gold_kmeans.py` : clustering + gold outputs
- `dashboard/streamlit_app.py` : dashboard for segmentation results
- `data/bronze|silver|gold` : medallion layers
- `mlruns/` : MLflow artifacts

## First-time setup
1. Copy env file:
   - `copy .env.example .env`
2. Download Kaggle API token:
   - Open Kaggle account settings
   - Create/copy API token (format like `KGAT_...`)
3. Fill `.env`:
   - `KAGGLE_API_TOKEN=KGAT_...`
4. Start services:
   - `docker compose up -d --build`

## Access
- Airflow UI: http://localhost:8080
  - user: `admin`
  - pass: `admin`
- MLflow UI: http://localhost:5000
- Dashboard: http://localhost:8501
- Spark Master UI: http://localhost:8081
- Spark Worker UI: http://localhost:8082

## Run pipeline
1. Open Airflow UI
2. Enable DAG `london_bike_clustering_pipeline`
3. Trigger DAG manually

## Kaggle API Token
This project uses env-based token auth.

Required:

1. Put your token in `.env` as `KAGGLE_API_TOKEN=KGAT_...`
2. Keep `KAGGLE_DATASET` in `.env` (or use default)

Do not commit `.env`. It is ignored by `.gitignore`.

## Output artifacts
- `data/silver/trips_clean.parquet`
- `data/gold/trips_clustered.parquet`
- `data/gold/cluster_profiles.parquet`
- `data/gold/cluster_profiles.json`
- `data/gold/kmeans_summary.json`

## Segmentation Method
The dashboard answers this topic:

`Segmentasi Pola Perjalanan Pengguna Sepeda London Menggunakan Algoritma K-Means Clustering`

K-Means is used because the trip records do not already have segment labels. The model groups trips by similarity across:

- trip duration
- start hour
- day of week
- weekday vs weekend behavior
- start and end station information, when available
- bike model, when available

The pipeline tests several values of `k`, then chooses the best one by silhouette score. The final dashboard does not only show cluster numbers. It also creates readable segment names such as commuter-style morning trips, weekend trips, or longer evening trips, based on each cluster profile.

## Easy Places to Change
Most clustering settings are at the top of `jobs/silver_to_gold_kmeans.py`:

- `K_RANGE`: candidate cluster counts to test
- `NUMERIC_CANDIDATES`: numeric features used by K-Means
- `CATEGORICAL_CANDIDATES`: categorical features used by K-Means
- `FEATURE_CATALOG`: explanation shown in the dashboard
- `SEGMENTATION_OBJECTIVE`: project objective shown in the dashboard
- `MIN_ROWS_FOR_CLUSTERING`: minimum clean rows required before modeling

The dashboard reads only the gold artifacts, so it can be changed independently from the Airflow pipeline.

## Run Dashboard
After the Airflow DAG finishes successfully, open:

- `http://localhost:8501`

If the dashboard says the gold data is missing, run the DAG first:

1. Open Airflow UI at `http://localhost:8080`
2. Enable `london_bike_clustering_pipeline`
3. Trigger the DAG manually
4. Refresh the dashboard

## Notes
- This is a development scaffold.
- Spark services use `apache/spark:3.5.1` image tags in Docker Compose.
- For production, use stronger secrets, role-based access, and externalized metadata/artifact storage.
