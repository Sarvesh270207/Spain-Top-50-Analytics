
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

print("\n========== EXPLICIT CONTENT ANALYSIS ==========\n")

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
    "is_explicit",
    "lifecycle_stage"
]

for column in required_lifecycle:
    if column not in lifecycle.columns:
        raise ValueError(f"Missing lifecycle column: {column}")

for column in required_stages:
    if column not in stages.columns:
        raise ValueError(f"Missing stage column: {column}")


# ==========================================
# 3. IDENTIFY EXPLICIT METADATA CONFLICTS
# ==========================================

# Count distinct explicit values for every track
explicit_consistency = (
    stages.groupby("track_key")
    .agg(
        explicit_value_count=("is_explicit", "nunique"),
        observations=("is_explicit", "count")
    )
    .reset_index()
)

# Tracks with exactly one explicit value are consistent
explicit_consistency["metadata_status"] = (
    explicit_consistency["explicit_value_count"]
    .map({
        1: "Consistent",
    })
    .fillna("Conflicting")
)

consistent_tracks = explicit_consistency[
    explicit_consistency["metadata_status"] == "Consistent"
].copy()

conflicting_tracks = explicit_consistency[
    explicit_consistency["metadata_status"] == "Conflicting"
].copy()

print("\n--- METADATA CONSISTENCY ---")
print("Total Tracks:", len(explicit_consistency))
print("Consistent Tracks:", len(consistent_tracks))
print("Conflicting Tracks:", len(conflicting_tracks))


# ==========================================
# 4. CREATE TRACK-LEVEL EXPLICIT CATEGORY
# ==========================================

# Retain only tracks with consistent explicit metadata
consistent_track_keys = consistent_tracks["track_key"]

clean_stages = stages[
    stages["track_key"].isin(consistent_track_keys)
].copy()

# Get one explicit value per track
track_explicit = (
    clean_stages.groupby("track_key")["is_explicit"]
    .first()
    .reset_index()
)

track_explicit["content_category"] = (
    track_explicit["is_explicit"]
    .map({
        True: "Explicit",
        False: "Non-Explicit"
    })
)

# Merge with track-level lifecycle metrics
analysis = lifecycle.merge(
    track_explicit[["track_key", "content_category"]],
    on="track_key",
    how="inner",
    validate="one_to_one"
)

print("\nAnalysis Dataset Shape:", analysis.shape)


# ==========================================
# 5. PERFORMANCE COMPARISON
# ==========================================

performance_summary = (
    analysis.groupby("content_category")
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
# 6. LIFECYCLE STAGE DISTRIBUTION
# ==========================================

stage_data = clean_stages.merge(
    track_explicit[["track_key", "content_category"]],
    on="track_key",
    how="inner"
)

stage_distribution = (
    stage_data.groupby(
        ["content_category", "lifecycle_stage"]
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
        "content_category"
    )["observations"].transform("sum")
    * 100
)

stage_distribution["percentage"] = (
    stage_distribution["percentage"].round(2)
)

print("\n--- LIFECYCLE STAGE DISTRIBUTION ---\n")
print(stage_distribution.to_string(index=False))


# ==========================================
# 7. TRACK-LEVEL POPULARITY COMPARISON
# ==========================================

popularity_summary = (
    analysis.groupby("content_category")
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
# 8. METADATA CONFLICT REPORT
# ==========================================

conflict_report = (
    stages.groupby("track_key")
    .agg(
        explicit_values=("is_explicit", "nunique"),
        observations=("is_explicit", "count")
    )
    .reset_index()
)

conflict_report = conflict_report[
    conflict_report["explicit_values"] > 1
].copy()

print("\n--- CONFLICTING TRACK DETAILS ---")
print("Conflicting Tracks:", len(conflict_report))


# ==========================================
# 9. VALIDATION
# ==========================================

validation = [
    {
        "metric": "Total Tracks in Lifecycle Dataset",
        "value": lifecycle["track_key"].nunique()
    },
    {
        "metric": "Tracks with Consistent Explicit Metadata",
        "value": len(consistent_tracks)
    },
    {
        "metric": "Tracks with Conflicting Explicit Metadata",
        "value": len(conflicting_tracks)
    },
    {
        "metric": "Tracks in Final Analysis",
        "value": analysis["track_key"].nunique()
    },
    {
        "metric": "Missing Content Categories",
        "value": analysis["content_category"].isna().sum()
    },
    {
        "metric": "Performance Summary Groups",
        "value": performance_summary["content_category"].nunique()
    },
    {
        "metric": "Stage Distribution Groups",
        "value": stage_distribution["content_category"].nunique()
    },
    {
        "metric": "Performance Track Counts Match",
        "value": (
            performance_summary["unique_tracks"].sum()
            == analysis["track_key"].nunique()
        )
    }
]

validation_df = pd.DataFrame(validation)


# ==========================================
# 10. SAVE OUTPUT FILES
# ==========================================

analysis.to_csv(
    OUTPUT_DIR / "explicit_content_track_analysis.csv",
    index=False
)

performance_summary.to_csv(
    OUTPUT_DIR / "explicit_performance_summary.csv",
    index=False
)

stage_distribution.to_csv(
    OUTPUT_DIR / "explicit_lifecycle_distribution.csv",
    index=False
)

popularity_summary.to_csv(
    OUTPUT_DIR / "explicit_popularity_summary.csv",
    index=False
)

conflict_report.to_csv(
    REPORT_DIR / "explicit_metadata_conflicts.csv",
    index=False
)

validation_df.to_csv(
    REPORT_DIR / "explicit_analysis_validation.csv",
    index=False
)


# ==========================================
# 11. FINAL OUTPUT
# ==========================================

print("\n--- VALIDATION REPORT ---\n")
print(validation_df.to_string(index=False))

print("\n--- OUTPUT FILES ---")
print("1. explicit_content_track_analysis.csv")
print("2. explicit_performance_summary.csv")
print("3. explicit_lifecycle_distribution.csv")
print("4. explicit_popularity_summary.csv")
print("5. explicit_metadata_conflicts.csv")
print("6. explicit_analysis_validation.csv")

print("\n========== ANALYSIS COMPLETED ==========\n")
