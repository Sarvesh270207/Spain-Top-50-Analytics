
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

LIFECYCLE_FILE = (
    BASE_DIR / "analysis_data" / "song_lifecycle_summary.csv"
)

STAGE_FILE = (
    BASE_DIR / "analysis_data" / "song_lifecycle_stages.csv"
)

OUTPUT_DIR = BASE_DIR / "analysis_data"
REPORT_DIR = BASE_DIR / "validation_reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== POPULARITY AND PERFORMANCE ANALYSIS ==========\n")

lifecycle = pd.read_csv(LIFECYCLE_FILE)
stages = pd.read_csv(STAGE_FILE)

print("Lifecycle Dataset Shape:", lifecycle.shape)
print("Stage Dataset Shape:", stages.shape)

required_lifecycle = [
    "track_key",
    "observed_chart_days",
    "calendar_span_days",
    "peak_position",
    "average_position",
    "days_to_peak",
    "average_popularity"
]

required_stages = [
    "track_key",
    "lifecycle_stage",
    "popularity"
]

for column in required_lifecycle:
    if column not in lifecycle.columns:
        raise ValueError(f"Missing lifecycle column: {column}")

for column in required_stages:
    if column not in stages.columns:
        raise ValueError(f"Missing stage column: {column}")


# ==========================================
# 3. PREPARE TRACK-LEVEL DATA
# ==========================================

# Ensure numeric columns
numeric_columns = [
    "observed_chart_days",
    "calendar_span_days",
    "peak_position",
    "average_position",
    "days_to_peak",
    "average_popularity"
]

for column in numeric_columns:
    lifecycle[column] = pd.to_numeric(
        lifecycle[column], errors="coerce"
    )

stages["popularity"] = pd.to_numeric(
    stages["popularity"], errors="coerce"
)

# Remove records with missing popularity
stages = stages.dropna(
    subset=["track_key", "popularity", "lifecycle_stage"]
).copy()

# Calculate average popularity from observation-level data
# This provides a consistent track-level popularity measure.
track_popularity = (
    stages.groupby("track_key")
    .agg(
        average_popularity=("popularity", "mean"),
        median_popularity=("popularity", "median"),
        minimum_popularity=("popularity", "min"),
        maximum_popularity=("popularity", "max"),
        popularity_observations=("popularity", "count")
    )
    .reset_index()
)

# Merge with lifecycle metrics
analysis = lifecycle.drop(
    columns=["average_popularity"],
    errors="ignore"
).merge(
    track_popularity,
    on="track_key",
    how="inner",
    validate="one_to_one"
)

analysis = analysis.dropna(
    subset=[
        "average_popularity",
        "observed_chart_days",
        "peak_position"
    ]
).copy()

print("\nFinal Track-Level Dataset Shape:", analysis.shape)


# ==========================================
# 4. POPULARITY DISTRIBUTION
# ==========================================

popularity_summary = analysis[
    "average_popularity"
].describe().round(2)

print("\n--- POPULARITY DISTRIBUTION ---\n")
print(popularity_summary.to_string())


# ==========================================
# 5. POPULARITY CATEGORY CLASSIFICATION
# ==========================================

analysis["popularity_category"] = pd.cut(
    analysis["average_popularity"],
    bins=[-0.01, 40, 60, 80, 100],
    labels=[
        "Low (0-40)",
        "Moderate (41-60)",
        "High (61-80)",
        "Very High (81-100)"
    ]
)

popularity_category_summary = (
    analysis.groupby(
        "popularity_category",
        observed=False
    )
    .agg(
        unique_tracks=("track_key", "nunique"),
        average_popularity=("average_popularity", "mean"),
        average_chart_days=("observed_chart_days", "mean"),
        median_chart_days=("observed_chart_days", "median"),
        average_peak_position=("peak_position", "mean"),
        average_position=("average_position", "mean"),
        average_days_to_peak=("days_to_peak", "mean")
    )
    .reset_index()
)

popularity_category_summary = (
    popularity_category_summary.round(2)
)

print("\n--- PERFORMANCE BY POPULARITY CATEGORY ---\n")
print(popularity_category_summary.to_string(index=False))


# ==========================================
# 6. POPULARITY VS LIFECYCLE METRICS
# ==========================================

correlation_columns = [
    "average_popularity",
    "observed_chart_days",
    "calendar_span_days",
    "peak_position",
    "average_position",
    "days_to_peak"
]

correlation_matrix = (
    analysis[correlation_columns]
    .corr(method="pearson")
    .round(3)
)

print("\n--- CORRELATION MATRIX ---\n")
print(correlation_matrix.to_string())


# ==========================================
# 7. POPULARITY BY LIFECYCLE STAGE
# ==========================================

stage_popularity = (
    stages.groupby("lifecycle_stage")
    .agg(
        observations=("track_key", "count"),
        unique_tracks=("track_key", "nunique"),
        average_popularity=("popularity", "mean"),
        median_popularity=("popularity", "median"),
        minimum_popularity=("popularity", "min"),
        maximum_popularity=("popularity", "max")
    )
    .reset_index()
)

stage_popularity = stage_popularity.round(2)

print("\n--- POPULARITY BY LIFECYCLE STAGE ---\n")
print(stage_popularity.to_string(index=False))


# ==========================================
# 8. TRACK-LEVEL POPULARITY AND CHART POSITION
# ==========================================

position_summary = (
    analysis.groupby("popularity_category")
    .agg(
        unique_tracks=("track_key", "nunique"),
        average_chart_position=("average_position", "mean"),
        average_peak_position=("peak_position", "mean"),
        average_chart_days=("observed_chart_days", "mean")
    )
    .reset_index()
)

position_summary = position_summary.round(2)

print("\n--- CHART POSITION BY POPULARITY CATEGORY ---\n")
print(position_summary.to_string(index=False))


# ==========================================
# 9. TOP AND BOTTOM POPULARITY TRACKS
# ==========================================

top_popularity_tracks = (
    analysis.sort_values(
        "average_popularity",
        ascending=False
    )
    .head(15)
)

bottom_popularity_tracks = (
    analysis.sort_values(
        "average_popularity",
        ascending=True
    )
    .head(15)
)

print("\n--- TOP 15 POPULARITY TRACKS ---\n")
print(
    top_popularity_tracks[
        [
            "track_key",
            "average_popularity",
            "observed_chart_days",
            "peak_position",
            "average_position"
        ]
    ].to_string(index=False)
)

print("\n--- BOTTOM 15 POPULARITY TRACKS ---\n")
print(
    bottom_popularity_tracks[
        [
            "track_key",
            "average_popularity",
            "observed_chart_days",
            "peak_position",
            "average_position"
        ]
    ].to_string(index=False)
)


# ==========================================
# 10. VALIDATION
# ==========================================

validation = [
    {
        "metric": "Total Tracks in Lifecycle Dataset",
        "value": lifecycle["track_key"].nunique()
    },
    {
        "metric": "Tracks in Final Analysis",
        "value": analysis["track_key"].nunique()
    },
    {
        "metric": "Missing Average Popularity",
        "value": analysis["average_popularity"].isna().sum()
    },
    {
        "metric": "Popularity Below 0",
        "value": (analysis["average_popularity"] < 0).sum()
    },
    {
        "metric": "Popularity Above 100",
        "value": (analysis["average_popularity"] > 100).sum()
    },
    {
        "metric": "Missing Popularity Categories",
        "value": analysis["popularity_category"].isna().sum()
    },
    {
        "metric": "Popularity Category Counts Match",
        "value": (
            popularity_category_summary["unique_tracks"].sum()
            == analysis["track_key"].nunique()
        )
    },
    {
        "metric": "Duplicate Track Records",
        "value": analysis["track_key"].duplicated().sum()
    }
]

validation_df = pd.DataFrame(validation)


# ==========================================
# 11. SAVE OUTPUT FILES
# ==========================================

analysis.to_csv(
    OUTPUT_DIR / "popularity_track_analysis.csv",
    index=False
)

popularity_category_summary.to_csv(
    OUTPUT_DIR / "popularity_category_summary.csv",
    index=False
)

correlation_matrix.to_csv(
    OUTPUT_DIR / "popularity_lifecycle_correlation.csv"
)

stage_popularity.to_csv(
    OUTPUT_DIR / "popularity_by_lifecycle_stage.csv",
    index=False
)

position_summary.to_csv(
    OUTPUT_DIR / "popularity_chart_position_summary.csv",
    index=False
)

top_popularity_tracks.to_csv(
    OUTPUT_DIR / "top_popularity_tracks.csv",
    index=False
)

bottom_popularity_tracks.to_csv(
    OUTPUT_DIR / "bottom_popularity_tracks.csv",
    index=False
)

validation_df.to_csv(
    REPORT_DIR / "popularity_analysis_validation.csv",
    index=False
)


# ==========================================
# 12. DISPLAY VALIDATION
# ==========================================

print("\n--- VALIDATION REPORT ---\n")
print(validation_df.to_string(index=False))

print("\n--- OUTPUT FILES ---")
print("1. popularity_track_analysis.csv")
print("2. popularity_category_summary.csv")
print("3. popularity_lifecycle_correlation.csv")
print("4. popularity_by_lifecycle_stage.csv")
print("5. popularity_chart_position_summary.csv")
print("6. top_popularity_tracks.csv")
print("7. bottom_popularity_tracks.csv")
print("8. popularity_analysis_validation.csv")

print("\n========== ANALYSIS COMPLETED ==========\n")
