from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st


DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
GOLD_DIR = DATA_DIR / "gold"
CLUSTERED_FILE = GOLD_DIR / "trips_clustered.parquet"
PROFILES_FILE = GOLD_DIR / "cluster_profiles.parquet"
SUMMARY_FILE = GOLD_DIR / "kmeans_summary.json"


st.set_page_config(
    page_title="Segmentasi Sepeda London",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def pct(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.1%}"


def number(value: float | int | None, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):,.1f}{suffix}"


summary = load_json(SUMMARY_FILE)
profiles = load_parquet(PROFILES_FILE)
trips = load_parquet(CLUSTERED_FILE)

st.title("Segmentasi Pola Perjalanan Pengguna Sepeda London")
st.caption("K-Means Clustering untuk membaca pola durasi, waktu, hari, dan rute perjalanan.")

if trips.empty or profiles.empty or not summary:
    st.warning(
        "Data gold belum tersedia. Jalankan pipeline Airflow sampai task "
        "`silver_to_gold_kmeans` selesai, lalu refresh dashboard ini."
    )
    st.code(
        "docker compose up -d --build\n"
        "Buka Airflow: http://localhost:8080\n"
        "Trigger DAG: london_bike_clustering_pipeline",
        language="bash",
    )
    st.stop()

with st.expander("Mengapa menggunakan segmentasi K-Means?", expanded=True):
    st.write(summary.get("objective", "-"))
    st.write(summary.get("why_kmeans", "-"))
    feature_reasons = summary.get("feature_reasons", {})
    if feature_reasons:
        st.write("Fitur yang digunakan dan alasannya:")
        st.dataframe(
            pd.DataFrame(
                [{"fitur": feature, "alasan": reason} for feature, reason in feature_reasons.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )

metric_cols = st.columns(4)
metric_cols[0].metric("Jumlah perjalanan", f"{len(trips):,}")
metric_cols[1].metric("Jumlah segmen terbaik", summary.get("best_k", "-"))
metric_cols[2].metric("Silhouette terbaik", number(summary.get("best_silhouette")))
metric_cols[3].metric("Fitur dipakai", len(summary.get("numeric_features", [])) + len(summary.get("categorical_features", [])))

st.divider()

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Profil Segmen")
    display_profiles = profiles.copy()
    if "trip_share" in display_profiles.columns:
        display_profiles["trip_share"] = display_profiles["trip_share"].map(pct)
    for col in ["avg_duration_min", "avg_start_hour", "avg_day_of_week", "weekend_share"]:
        if col in display_profiles.columns and col != "weekend_share":
            display_profiles[col] = display_profiles[col].map(lambda value: number(value))
    if "weekend_share" in display_profiles.columns:
        display_profiles["weekend_share"] = display_profiles["weekend_share"].map(pct)

    st.dataframe(display_profiles, use_container_width=True, hide_index=True)

with right:
    st.subheader("Distribusi Perjalanan")
    if {"segment_name", "cluster"}.issubset(trips.columns):
        counts = trips["segment_name"].value_counts().sort_values(ascending=True)
        st.bar_chart(counts)

st.divider()

selected_segments = st.multiselect(
    "Pilih segmen",
    options=profiles["segment_name"].tolist(),
    default=profiles["segment_name"].tolist(),
)

filtered = trips[trips["segment_name"].isin(selected_segments)] if selected_segments else trips.iloc[0:0]

chart_cols = st.columns(2)
with chart_cols[0]:
    st.subheader("Rata-rata Durasi per Segmen")
    if {"segment_name", "trip_duration_min"}.issubset(filtered.columns):
        duration = filtered.groupby("segment_name")["trip_duration_min"].mean().sort_values()
        st.bar_chart(duration)
    else:
        st.info("Kolom durasi tidak tersedia di output.")

with chart_cols[1]:
    st.subheader("Pola Jam Mulai")
    if {"segment_name", "start_hour"}.issubset(filtered.columns):
        hourly = (
            filtered.groupby(["start_hour", "segment_name"])
            .size()
            .reset_index(name="trip_count")
            .pivot(index="start_hour", columns="segment_name", values="trip_count")
            .fillna(0)
        )
        st.line_chart(hourly)
    else:
        st.info("Kolom jam mulai tidak tersedia di output.")

detail_cols = st.columns(2)
with detail_cols[0]:
    st.subheader("Hari Kerja vs Akhir Pekan")
    if {"segment_name", "is_weekend"}.issubset(filtered.columns):
        weekend = (
            filtered.assign(day_type=filtered["is_weekend"].map({0: "Hari kerja", 1: "Akhir pekan"}))
            .groupby(["segment_name", "day_type"])
            .size()
            .reset_index(name="trip_count")
            .pivot(index="segment_name", columns="day_type", values="trip_count")
            .fillna(0)
        )
        st.bar_chart(weekend)
    else:
        st.info("Kolom akhir pekan tidak tersedia di output.")

with detail_cols[1]:
    st.subheader("Evaluasi K")
    scores = summary.get("scores", {})
    if scores:
        score_df = pd.DataFrame(
            [{"k": int(k), "silhouette": v} for k, v in scores.items()]
        ).sort_values("k")
        st.line_chart(score_df, x="k", y="silhouette")
    else:
        st.info("Skor silhouette belum tersedia.")

st.divider()

st.subheader("Data Perjalanan Terklaster")
visible_columns = [
    "segment_name",
    "cluster",
    "trip_duration_min",
    "start_hour",
    "day_of_week",
    "is_weekend",
    "start_station",
    "end_station",
    "bike_model",
]
visible_columns = [col for col in visible_columns if col in filtered.columns]
st.dataframe(filtered[visible_columns].head(500), use_container_width=True, hide_index=True)
