
import pandas as pd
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

print("\n========== ALBUM VS SINGLE ANALYSIS ==========\n")

lifecycle = pd.read_csv(LIFECYCLE_FILE)
stages = pd.read_csv(STAGE_FILE)

print("Lifecycle Dataset Shape:", lifecycle.shape)
print("Stage Dataset Shape:", stages.shape)

required_lifecycle = [
    "track_key",
    "observed_chart_days",
    "calendar_span_days",
    "peak_position",
    "days_to_peak",
    "average_popularity"
]

required_stages = [
    "track_key",
    "album_type",
    "lifecycle_stage"
]

for column in required_lifecycle:
    if column not in lifecycle.columns:
        raise ValueError(f"Missing lifecycle column: {column}")

for column in required_stages:
    if column not in stages.columns:
        raise ValueError(f"Missing stage column: {column}")


# ==========================================
# 3. NORMALIZE ALBUM TYPE
# ==========================================

stages["album_type"] = (
    stages["album_type"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Keep only recognized release types
stages = stages[
    stages["album_type"].isin(["single", "album"])
].copy()


# ==========================================
# 4. IDENTIFY METADATA CONFLICTS
# ==========================================

album_consistency = (
    stages.groupby("track_key")
    .agg(
        album_type_count=("album_type", "nunique"),
        observations=("album_type", "count")
    )
    .reset_index()
)

album_consistency["metadata_status"] = (
    album_consistency["album_type_count"]
    .map({1: "Consistent"})
    .fillna("Conflicting")
)

consistent_tracks = album_consistency[
    album_consistency["metadata_status"] == "Consistent"
].copy()

conflicting_tracks = album_consistency[
    album_consistency["metadata_status"] == "Conflicting"
].copy()

print("\n--- METADATA CONSISTENCY ---")
print("Total Tracks:", len(album_consistency))
print("Consistent Tracks:", len(consistent_tracks))
print("Conflicting Tracks:", len(conflicting_tracks))


# ==========================================
# 5. CREATE TRACK-LEVEL RELEASE CATEGORY
# ==========================================

consistent_keys = consistent_tracks["track_key"]

clean_stages = stages[
    stages["track_key"].isin(consistent_keys)
].copy()

track_album_type = (
    clean_stages.groupby("track_key")["album_type"]
    .first()
    .reset_index()
)

track_album_type = track_album_type.rename(
    columns={"album_type": "release_category"}
)

# Merge with lifecycle metrics
analysis = lifecycle.merge(
    track_album_type,
    on="track_key",
    how="inner",
    validate="one_to_one"
)

print("\nAnalysis Dataset Shape:", analysis.shape)


# ==========================================
# 6. PERFORMANCE COMPARISON
# ==========================================

performance_summary = (
    analysis.groupby("release_category")
    .agg(
        unique_tracks=("track_key", "nunique"),
        average_chart_days=("observed_chart_days", "mean"),
        median_chart_days=("observed_chart_days", "median"),
        average_calendar_span=("calendar_span_days", "mean"),
        average_peak_position=("peak_position", "mean"),
        average_days_to_peak=("days_to_peak", "mean"),
        median_days_to_peak=("days_to_peak", "median"),
        average_popularity=("average_popularity", "mean")
    )
    .reset_index()
)

performance_summary = performance_summary.round(2)

print("\n--- PERFORMANCE COMPARISON ---\n")
print(performance_summary.to_string(index=False))


# ==========================================
# 7. LIFECYCLE STAGE DISTRIBUTION
# ==========================================

stage_data = clean_stages.merge(
    track_album_type,
    on="track_key",
    how="inner"
)

stage_distribution = (
    stage_data.groupby(
        ["release_category", "lifecycle_stage"]
    )
    .agg(
        observations=("track_key", "count"),
        unique_tracks=("track_key", "nunique")
    )
    .reset_index()
)

stage_distribution["percentage"] = (
    stage_distribution["observations"]
    / stage_distribution.groupby(
        "release_category"
    )["observations"].transform("sum")
    * 100
)

stage_distribution["percentage"] = (
    stage_distribution["percentage"].round(2)
)

print("\n--- LIFECYCLE STAGE DISTRIBUTION ---\n")
print(stage_distribution.to_string(index=False))


# ==========================================
# 8. POPULARITY COMPARISON
# ==========================================

popularity_summary = (
    analysis.groupby("release_category")
    .agg(
        tracks=("track_key", "count"),
        minimum_popularity=("average_popularity", "min"),
        maximum_popularity=("average_popularity", "max"),
        average_popularity=("average_popularity", "mean"),
        median_popularity=("average_popularity", "median")
    )
    .reset_index()
)

popularity_summary = popularity_summary.round(2)

print("\n--- POPULARITY COMPARISON ---\n")
print(popularity_summary.to_string(index=False))


# ==========================================
# 9. RELEASE TYPE METADATA CONFLICT REPORT
# ==========================================

conflict_report = (
    stages.groupby("track_key")
    .agg(
        album_type_values=("album_type", "nunique"),
        observations=("album_type", "count")
    )
    .reset_index()
)

conflict_report = conflict_report[
    conflict_report["album_type_values"] > 1
].copy()

print("\n--- CONFLICTING RELEASE TYPE DETAILS ---")
print("Conflicting Tracks:", len(conflict_report))


# ==========================================
# 10. VALIDATION
# ==========================================

validation = [
    {
        "metric": "Total Tracks in Lifecycle Dataset",
        "value": lifecycle["track_key"].nunique()
    },
    {
        "metric": "Tracks with Consistent Release Type",
        "value": len(consistent_tracks)
    },
    {
        "metric": "Tracks with Conflicting Release Type",
        "value": len(conflicting_tracks)
    },
    {
        "metric": "Tracks in Final Analysis",
        "value": analysis["track_key"].nunique()
    },
    {
        "metric": "Missing Release Categories",
        "value": analysis["release_category"].isna().sum()
    },
    {
        "metric": "Release Categories in Analysis",
        "value": analysis["release_category"].nunique()
    },
    {
        "metric": "Performance Track Counts Match",
        "value": (
            performance_summary["unique_tracks"].sum()
            == analysis["track_key"].nunique()
        )
    },
    {
        "metric": "Stage Distribution Counts Match",
        "value": (
            stage_distribution["observations"].sum()
            == len(stage_data)
        )
    }
]

validation_df = pd.DataFrame(validation)


# ==========================================
# 11. SAVE OUTPUT FILES
# ==========================================

analysis.to_csv(
    OUTPUT_DIR / "album_single_track_analysis.csv",
    index=False
)

performance_summary.to_csv(
    OUTPUT_DIR / "album_single_performance_summary.csv",
    index=False
)

stage_distribution.to_csv(
    OUTPUT_DIR / "album_single_lifecycle_distribution.csv",
    index=False
)

popularity_summary.to_csv(
    OUTPUT_DIR / "album_single_popularity_summary.csv",
    index=False
)

conflict_report.to_csv(
    REPORT_DIR / "album_type_metadata_conflicts.csv",
    index=False
)

validation_df.to_csv(
    REPORT_DIR / "album_single_analysis_validation.csv",
    index=False
)


# ==========================================
# 12. FINAL OUTPUT
# ==========================================

print("\n--- VALIDATION REPORT ---\n")
print(validation_df.to_string(index=False))

print("\n--- OUTPUT FILES ---")
print("1. album_single_track_analysis.csv")
print("2. album_single_performance_summary.csv")
print("3. album_single_lifecycle_distribution.csv")
print("4. album_single_popularity_summary.csv")
print("5. album_type_metadata_conflicts.csv")
print("6. album_single_analysis_validation.csv")

print("\n========== ANALYSIS COMPLETED ==========\n")
