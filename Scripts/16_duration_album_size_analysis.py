
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

ANALYSIS_FILE = (
    BASE_DIR / "analysis_data" / "Spain_Top50_Analysis_Ready.csv"
)

LIFECYCLE_FILE = (
    BASE_DIR / "analysis_data" / "song_lifecycle_summary.csv"
)

OUTPUT_DIR = BASE_DIR / "analysis_data"
REPORT_DIR = BASE_DIR / "validation_reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== DURATION AND ALBUM SIZE ANALYSIS ==========\n")

df = pd.read_csv(ANALYSIS_FILE)
lifecycle = pd.read_csv(LIFECYCLE_FILE)

print("Analysis Dataset Shape:", df.shape)
print("Lifecycle Dataset Shape:", lifecycle.shape)

required_columns = [
    "track_key",
    "duration_ms",
    "total_tracks",
    "album_type",
    "is_explicit",
    "popularity"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

lifecycle_columns = [
    "track_key",
    "observed_chart_days",
    "calendar_span_days",
    "peak_position",
    "days_to_peak",
    "average_popularity"
]

for column in lifecycle_columns:
    if column not in lifecycle.columns:
        raise ValueError(f"Missing lifecycle column: {column}")


# ==========================================
# 3. PREPARE TRACK-LEVEL DATA
# ==========================================

# Convert numeric columns
numeric_columns = [
    "duration_ms",
    "total_tracks",
    "popularity"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Convert duration to minutes
df["duration_minutes"] = df["duration_ms"] / 60000

# Normalize release type
df["album_type"] = (
    df["album_type"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Keep recognized release types
df = df[
    df["album_type"].isin(["single", "album"])
].copy()


# ==========================================
# 4. IDENTIFY METADATA CONFLICTS
# ==========================================

metadata_consistency = (
    df.groupby("track_key")
    .agg(
        duration_count=("duration_ms", "nunique"),
        album_size_count=("total_tracks", "nunique"),
        album_type_count=("album_type", "nunique")
    )
    .reset_index()
)

metadata_consistency["duration_status"] = np.where(
    metadata_consistency["duration_count"] == 1,
    "Consistent",
    "Conflicting"
)

metadata_consistency["album_size_status"] = np.where(
    metadata_consistency["album_size_count"] == 1,
    "Consistent",
    "Conflicting"
)

metadata_consistency["album_type_status"] = np.where(
    metadata_consistency["album_type_count"] == 1,
    "Consistent",
    "Conflicting"
)

metadata_consistency["metadata_status"] = np.where(
    (
        (metadata_consistency["duration_count"] == 1)
        & (metadata_consistency["album_size_count"] == 1)
        & (metadata_consistency["album_type_count"] == 1)
    ),
    "Consistent",
    "Conflicting"
)

consistent_keys = metadata_consistency.loc[
    metadata_consistency["metadata_status"] == "Consistent",
    "track_key"
]

conflict_report = metadata_consistency[
    metadata_consistency["metadata_status"] == "Conflicting"
].copy()

print("\n--- METADATA CONSISTENCY ---")
print("Total Tracks:", len(metadata_consistency))
print("Consistent Tracks:", len(consistent_keys))
print("Conflicting Tracks:", len(conflict_report))


# ==========================================
# 5. CREATE TRACK-LEVEL DATASET
# ==========================================

clean_df = df[
    df["track_key"].isin(consistent_keys)
].copy()

# One row per track because metadata is consistent
track_metadata = (
    clean_df.groupby("track_key")
    .agg(
        duration_ms=("duration_ms", "first"),
        duration_minutes=("duration_minutes", "first"),
        total_tracks=("total_tracks", "first"),
        album_type=("album_type", "first"),
        is_explicit=("is_explicit", "first")
    )
    .reset_index()
)

# Merge lifecycle metrics
analysis = lifecycle.merge(
    track_metadata,
    on="track_key",
    how="inner",
    validate="one_to_one"
)

print("\nFinal Track-Level Dataset Shape:", analysis.shape)


# ==========================================
# 6. CREATE DURATION CATEGORIES
# ==========================================

analysis["duration_category"] = pd.cut(
    analysis["duration_minutes"],
    bins=[0, 2, 3, 4, 5, float("inf")],
    labels=[
        "Under 2 min",
        "2-3 min",
        "3-4 min",
        "4-5 min",
        "Over 5 min"
    ],
    right=False
)

duration_summary = (
    analysis.groupby(
        "duration_category",
        observed=False
    )
    .agg(
        unique_tracks=("track_key", "nunique"),
        average_chart_days=("observed_chart_days", "mean"),
        median_chart_days=("observed_chart_days", "median"),
        average_peak_position=("peak_position", "mean"),
        average_popularity=("average_popularity", "mean")
    )
    .reset_index()
)

duration_summary = duration_summary.round(2)

print("\n--- DURATION CATEGORY ANALYSIS ---\n")
print(duration_summary.to_string(index=False))


# ==========================================
# 7. DURATION AND RELEASE TYPE COMPARISON
# ==========================================

duration_release_summary = (
    analysis.groupby("album_type")
    .agg(
        unique_tracks=("track_key", "nunique"),
        average_duration=("duration_minutes", "mean"),
        median_duration=("duration_minutes", "median"),
        average_chart_days=("observed_chart_days", "mean"),
        average_peak_position=("peak_position", "mean"),
        average_popularity=("average_popularity", "mean")
    )
    .reset_index()
)

duration_release_summary = duration_release_summary.round(2)

print("\n--- DURATION BY RELEASE TYPE ---\n")
print(duration_release_summary.to_string(index=False))


# ==========================================
# 8. ALBUM SIZE ANALYSIS
# ==========================================

# Album size groups
analysis["album_size_category"] = pd.cut(
    analysis["total_tracks"],
    bins=[0, 5, 10, 15, 20, float("inf")],
    labels=[
        "1-5 tracks",
        "6-10 tracks",
        "11-15 tracks",
        "16-20 tracks",
        "Over 20 tracks"
    ]
)

album_size_summary = (
    analysis.groupby(
        "album_size_category",
        observed=False
    )
    .agg(
        unique_tracks=("track_key", "nunique"),
        average_chart_days=("observed_chart_days", "mean"),
        median_chart_days=("observed_chart_days", "median"),
        average_peak_position=("peak_position", "mean"),
        average_popularity=("average_popularity", "mean")
    )
    .reset_index()
)

album_size_summary = album_size_summary.round(2)

print("\n--- ALBUM SIZE ANALYSIS ---\n")
print(album_size_summary.to_string(index=False))


# ==========================================
# 9. CORRELATION ANALYSIS
# ==========================================

correlation_columns = [
    "duration_minutes",
    "total_tracks",
    "observed_chart_days",
    "calendar_span_days",
    "peak_position",
    "days_to_peak",
    "average_popularity"
]

correlation_matrix = (
    analysis[correlation_columns]
    .corr(method="pearson")
    .round(3)
)

print("\n--- CORRELATION MATRIX ---\n")
print(correlation_matrix.to_string())


# ==========================================
# 10. DURATION AND ALBUM SIZE BY RELEASE TYPE
# ==========================================

release_size_summary = (
    analysis.groupby(
        ["album_type", "album_size_category"],
        observed=False
    )
    .agg(
        unique_tracks=("track_key", "nunique"),
        average_chart_days=("observed_chart_days", "mean"),
        average_popularity=("average_popularity", "mean")
    )
    .reset_index()
)

release_size_summary = release_size_summary.round(2)

print("\n--- RELEASE TYPE AND ALBUM SIZE ---\n")
print(release_size_summary.to_string(index=False))


# ==========================================
# 11. VALIDATION
# ==========================================

validation = [
    {
        "metric": "Total Tracks in Analysis",
        "value": analysis["track_key"].nunique()
    },
    {
        "metric": "Missing Duration Values",
        "value": analysis["duration_minutes"].isna().sum()
    },
    {
        "metric": "Missing Album Size Values",
        "value": analysis["total_tracks"].isna().sum()
    },
    {
        "metric": "Non-Positive Duration Values",
        "value": (analysis["duration_minutes"] <= 0).sum()
    },
    {
        "metric": "Non-Positive Album Size Values",
        "value": (analysis["total_tracks"] <= 0).sum()
    },
    {
        "metric": "Missing Duration Categories",
        "value": analysis["duration_category"].isna().sum()
    },
    {
        "metric": "Missing Album Size Categories",
        "value": analysis["album_size_category"].isna().sum()
    },
    {
        "metric": "Duration Category Counts Match",
        "value": (
            duration_summary["unique_tracks"].sum()
            == analysis["track_key"].nunique()
        )
    },
    {
        "metric": "Album Size Category Counts Match",
        "value": (
            album_size_summary["unique_tracks"].sum()
            == analysis["track_key"].nunique()
        )
    }
]

validation_df = pd.DataFrame(validation)


# ==========================================
# 12. SAVE OUTPUT FILES
# ==========================================

analysis.to_csv(
    OUTPUT_DIR / "duration_album_size_track_analysis.csv",
    index=False
)

duration_summary.to_csv(
    OUTPUT_DIR / "duration_category_summary.csv",
    index=False
)

duration_release_summary.to_csv(
    OUTPUT_DIR / "duration_release_type_summary.csv",
    index=False
)

album_size_summary.to_csv(
    OUTPUT_DIR / "album_size_summary.csv",
    index=False
)

correlation_matrix.to_csv(
    OUTPUT_DIR / "duration_album_size_correlation.csv"
)

release_size_summary.to_csv(
    OUTPUT_DIR / "release_type_album_size_summary.csv",
    index=False
)

conflict_report.to_csv(
    REPORT_DIR / "duration_album_metadata_conflicts.csv",
    index=False
)

validation_df.to_csv(
    REPORT_DIR / "duration_album_size_validation.csv",
    index=False
)


# ==========================================
# 13. DISPLAY VALIDATION AND OUTPUTS
# ==========================================

print("\n--- VALIDATION REPORT ---\n")
print(validation_df.to_string(index=False))

print("\n--- OUTPUT FILES ---")
print("1. duration_album_size_track_analysis.csv")
print("2. duration_category_summary.csv")
print("3. duration_release_type_summary.csv")
print("4. album_size_summary.csv")
print("5. duration_album_size_correlation.csv")
print("6. release_type_album_size_summary.csv")
print("7. duration_album_metadata_conflicts.csv")
print("8. duration_album_size_validation.csv")

print("\n========== ANALYSIS COMPLETED ==========\n")
