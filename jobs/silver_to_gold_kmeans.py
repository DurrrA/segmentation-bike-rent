from __future__ import annotations

import json
from pathlib import Path

import mlflow
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import Window


SILVER_FILE = "/opt/airflow/data/silver/trips_clean.parquet"
GOLD_DIR = "/opt/airflow/data/gold"

K_RANGE = range(2, 9)
RANDOM_STATE = 42
MIN_ROWS_FOR_CLUSTERING = 100
MAX_MODEL_ROWS = 80000

NUMERIC_CANDIDATES = [
    "trip_duration_min",
    "start_hour",
    "day_of_week",
    "is_weekend",
    "start_station_number",
    "end_station_number",
]
CATEGORICAL_CANDIDATES = ["bike_model", "start_station", "end_station"]

SEGMENTATION_OBJECTIVE = (
    "Segmentasi pola perjalanan pengguna sepeda London berdasarkan durasi, "
    "waktu perjalanan, hari perjalanan, dan rute/stasiun yang digunakan."
)

FEATURE_CATALOG = {
    "trip_duration_min": "Membedakan perjalanan singkat, normal, dan panjang.",
    "start_hour": "Menangkap pola jam sibuk pagi, siang, sore, dan malam.",
    "day_of_week": "Membedakan pola hari kerja dan akhir pekan.",
    "is_weekend": "Memperjelas perilaku commuting dibanding perjalanan santai.",
    "start_station_number": "Menangkap titik awal perjalanan yang sering dipakai.",
    "end_station_number": "Menangkap titik akhir perjalanan yang sering dipakai.",
    "bike_model": "Membedakan pola penggunaan berdasarkan tipe sepeda jika tersedia.",
    "start_station": "Menangkap area asal perjalanan jika nama stasiun tersedia.",
    "end_station": "Menangkap area tujuan perjalanan jika nama stasiun tersedia.",
}


def period_name(hour: float | None) -> str:
    if hour is None:
        return "Waktu tidak diketahui"
    h = int(round(float(hour)))
    if 5 <= h <= 10:
        return "Pagi"
    if 11 <= h <= 15:
        return "Siang"
    if 16 <= h <= 20:
        return "Sore"
    return "Malam"


def duration_name(duration: float | None, median_duration: float) -> str:
    if duration is None:
        return "Durasi tidak diketahui"
    d = float(duration)
    if d <= median_duration * 0.75:
        return "Singkat"
    if d >= median_duration * 1.35:
        return "Panjang"
    return "Normal"


def segment_name(avg_start_hour: float | None, avg_duration_min: float | None, weekend_share: float | None, median_duration: float) -> str:
    period = period_name(avg_start_hour)
    duration = duration_name(avg_duration_min, median_duration)
    ws = float(weekend_share) if weekend_share is not None else 0.0
    if ws >= 0.6:
        return f"Perjalanan Akhir Pekan {duration}"
    if period in {"Pagi", "Sore"} and duration in {"Singkat", "Normal"}:
        return f"Komuter {period} {duration}"
    return f"Perjalanan {period} {duration}"


def segment_description(avg_duration_min: float | None, avg_start_hour: float | None, weekend_share: float | None, top_start_station: str | None, top_end_station: str | None) -> str:
    dur = 0.0 if avg_duration_min is None else float(avg_duration_min)
    hour = 0.0 if avg_start_hour is None else float(avg_start_hour)
    ws = 0.0 if weekend_share is None else float(weekend_share)
    parts = [
        f"Rata-rata durasi {dur:.1f} menit",
        f"jam mulai sekitar {hour:.1f}",
        f"{ws:.0%} perjalanan terjadi pada akhir pekan",
    ]
    if top_start_station:
        parts.append(f"asal paling umum: {top_start_station}")
    if top_end_station:
        parts.append(f"tujuan paling umum: {top_end_station}")
    return "; ".join(parts) + "."


def build_features(df, numeric_features: list[str], categorical_features: list[str]):
    stages = []
    cat_index_cols = []
    cat_ohe_cols = []

    for col in categorical_features:
        idx_col = f"{col}_idx"
        ohe_col = f"{col}_ohe"
        stages.append(StringIndexer(inputCol=col, outputCol=idx_col, handleInvalid="skip"))
        cat_index_cols.append(idx_col)
        cat_ohe_cols.append(ohe_col)

    if cat_index_cols:
        stages.append(OneHotEncoder(inputCols=cat_index_cols, outputCols=cat_ohe_cols, handleInvalid="keep"))

    raw_features = numeric_features + cat_ohe_cols
    stages.append(VectorAssembler(inputCols=raw_features, outputCol="raw_features", handleInvalid="skip"))
    stages.append(StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True))

    pipe = Pipeline(stages=stages)
    fitted = pipe.fit(df)
    transformed = fitted.transform(df)
    return fitted, transformed


def run() -> None:
    spark = (
        SparkSession.builder.appName("london-bike-kmeans-spark")
        .master("local[*]")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    if not Path(SILVER_FILE).exists():
        raise RuntimeError("Silver file not found. Run bronze_to_silver first.")

    Path(GOLD_DIR).mkdir(parents=True, exist_ok=True)

    df = spark.read.parquet(SILVER_FILE)

    if "start_date" in df.columns:
        ts = F.to_timestamp("start_date")
        df = df.withColumn("start_hour", F.hour(ts)).withColumn("day_of_week", F.dayofweek(ts) - 1)
    if "day_of_week" in df.columns:
        df = df.withColumn("is_weekend", F.when(F.col("day_of_week").isin([5, 6]), F.lit(1)).otherwise(F.lit(0)))

    numeric_features = [c for c in NUMERIC_CANDIDATES if c in df.columns]
    categorical_features = [c for c in CATEGORICAL_CANDIDATES if c in df.columns]
    used_cols = numeric_features + categorical_features
    if not used_cols:
        raise RuntimeError("No usable features for clustering.")

    model_df = df.select(*used_cols).dropna()
    row_count = model_df.count()
    if row_count < MIN_ROWS_FOR_CLUSTERING:
        raise RuntimeError("Not enough clean rows for clustering after preprocessing.")
    if row_count > MAX_MODEL_ROWS:
        frac = MAX_MODEL_ROWS / float(row_count)
        model_df = model_df.sample(withReplacement=False, fraction=frac, seed=RANDOM_STATE)
        row_count = model_df.count()
        print(f"Model rows capped to approximately {row_count}.")

    feature_pipe, transformed_df = build_features(model_df, numeric_features, categorical_features)

    evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster", metricName="silhouette")
    mlflow.set_experiment("london-bike-kmeans")

    best_k = None
    best_score = -1.0
    scores: dict[str, float] = {}

    for k in K_RANGE:
        print(f"Training Spark KMeans for k={k}...")
        with mlflow.start_run(run_name=f"kmeans_k_{k}"):
            kmeans = KMeans(featuresCol="features", predictionCol="cluster", k=k, seed=RANDOM_STATE)
            model = kmeans.fit(transformed_df)
            pred = model.transform(transformed_df)
            score = float(evaluator.evaluate(pred))
            print(f"k={k} silhouette={score:.4f}")
            mlflow.log_param("k", k)
            mlflow.log_param("features", ",".join(used_cols))
            mlflow.log_metric("silhouette", score)
            scores[str(k)] = score
            if score > best_score:
                best_score = score
                best_k = k

    assert best_k is not None

    print(f"Training final Spark KMeans with best_k={best_k}...")
    final_features_df = feature_pipe.transform(df.select(*used_cols).dropna())
    final_model = KMeans(featuresCol="features", predictionCol="cluster", k=best_k, seed=RANDOM_STATE).fit(final_features_df)
    clustered_core = final_model.transform(final_features_df).drop("raw_features", "features")

    join_cols = used_cols
    clustered = df.join(clustered_core.select(*join_cols, "cluster"), on=join_cols, how="inner")

    total_rows = clustered.count()
    global_median_duration_row = clustered.approxQuantile("trip_duration_min", [0.5], 0.01) if "trip_duration_min" in clustered.columns else [0.0]
    global_median_duration = float(global_median_duration_row[0] if global_median_duration_row else 0.0)

    agg_exprs = [F.count("*").alias("trip_count")]
    if "trip_duration_min" in clustered.columns:
        agg_exprs.append(F.avg("trip_duration_min").alias("avg_duration_min"))
    if "start_hour" in clustered.columns:
        agg_exprs.append(F.avg("start_hour").alias("avg_start_hour"))
    if "day_of_week" in clustered.columns:
        agg_exprs.append(F.avg("day_of_week").alias("avg_day_of_week"))
    if "is_weekend" in clustered.columns:
        agg_exprs.append(F.avg("is_weekend").alias("weekend_share"))

    profiles_df = clustered.groupBy("cluster").agg(*agg_exprs)
    profiles_pd = profiles_df.toPandas()
    profiles_pd["trip_share"] = profiles_pd["trip_count"] / max(total_rows, 1)

    # Top station helpers
    def top_value(col_name: str) -> dict[int, str]:
        if col_name not in clustered.columns:
            return {}
        top_rows = (
            clustered.groupBy("cluster", col_name)
            .count()
            .withColumn("rn", F.row_number().over(Window.partitionBy("cluster").orderBy(F.desc("count"))))
            .filter(F.col("rn") == 1)
            .select("cluster", col_name)
            .collect()
        )
        return {int(r["cluster"]): r[col_name] for r in top_rows}

    top_start = top_value("start_station")
    top_end = top_value("end_station")
    top_bike = top_value("bike_model")

    profiles_pd["top_start_station"] = profiles_pd["cluster"].map(top_start)
    profiles_pd["top_end_station"] = profiles_pd["cluster"].map(top_end)
    profiles_pd["top_bike_model"] = profiles_pd["cluster"].map(top_bike)

    profiles_pd["segment_name"] = profiles_pd.apply(
        lambda r: segment_name(r.get("avg_start_hour"), r.get("avg_duration_min"), r.get("weekend_share"), global_median_duration),
        axis=1,
    )
    profiles_pd["segment_description"] = profiles_pd.apply(
        lambda r: segment_description(
            r.get("avg_duration_min"),
            r.get("avg_start_hour"),
            r.get("weekend_share"),
            r.get("top_start_station"),
            r.get("top_end_station"),
        ),
        axis=1,
    )

    profiles_pd = profiles_pd.sort_values("cluster")
    profiles_spark = spark.createDataFrame(profiles_pd)
    clustered = clustered.join(profiles_spark.select("cluster", "segment_name"), on="cluster", how="left")

    clustered.write.mode("overwrite").parquet(f"{GOLD_DIR}/trips_clustered.parquet")
    profiles_spark.write.mode("overwrite").parquet(f"{GOLD_DIR}/cluster_profiles.parquet")

    with Path(f"{GOLD_DIR}/cluster_profiles.json").open("w", encoding="utf-8") as f:
        json.dump(profiles_pd.to_dict(orient="records"), f, indent=2, default=str)

    summary = {
        "objective": SEGMENTATION_OBJECTIVE,
        "why_kmeans": (
            "K-Means dipakai karena tujuannya adalah mengelompokkan perjalanan tanpa label "
            "berdasarkan kemiripan fitur numerik dan kategorikal yang sudah ditransformasi."
        ),
        "engine": "pyspark",
        "best_k": best_k,
        "best_silhouette": best_score,
        "scores": scores,
        "rows_clustered": int(total_rows),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_reasons": {col: FEATURE_CATALOG[col] for col in used_cols if col in FEATURE_CATALOG},
        "artifacts": {
            "clustered_trips": "data/gold/trips_clustered.parquet",
            "cluster_profiles": "data/gold/cluster_profiles.parquet",
            "cluster_profiles_json": "data/gold/cluster_profiles.json",
            "summary": "data/gold/kmeans_summary.json",
        },
    }
    with Path(f"{GOLD_DIR}/kmeans_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Gold artifacts written:")
    print(Path(GOLD_DIR) / "trips_clustered.parquet")
    print(Path(GOLD_DIR) / "cluster_profiles.parquet")
    print(Path(GOLD_DIR) / "cluster_profiles.json")
    print(Path(GOLD_DIR) / "kmeans_summary.json")
    spark.stop()


if __name__ == "__main__":
    run()
