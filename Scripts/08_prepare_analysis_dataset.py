
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "cleaned_data" / "Spain_Top50_Cleaned.csv"
OUTPUT_DIR = BASE_DIR / "analysis_data"
REPORT_DIR = BASE_DIR / "validation_reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Spain_Top50_Analysis_Ready.csv"
CONFLICT_FILE = REPORT_DIR / "analysis_metadata_conflicts.csv"
DAILY_REPORT_FILE = REPORT_DIR / "analysis_daily_validation.csv"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"],
    format="%d-%m-%Y",
    errors="coerce"
)

print("\n========== ANALYSIS DATA PREPARATION ==========")
print("Original Shape:", df.shape)

# ==========================================
# 3. CREATE STANDARDIZED TRACK IDENTIFIERS
# ==========================================

df["song_key"] = df["song"].astype(str).str.strip().str.casefold()
df["artist_key"] = df["artist"].astype(str).str.strip().str.casefold()

df["track_key"] = df["song_key"] + "||" + df["artist_key"]

# ==========================================
# 4. IDENTIFY METADATA CONFLICTS
# ==========================================

metadata_columns = [
    "duration_ms",
    "album_type",
    "total_tracks",
    "is_explicit"
]

grouped = df.groupby("track_key")

conflict_summary = grouped.agg(
    song=("song", "first"),
    artist=("artist", "first"),
    observations=("track_key", "size"),
    first_seen=("date", "min"),
    last_seen=("date", "max"),
    duration_count=("duration_ms", "nunique"),
    album_type_count=("album_type", "nunique"),
    total_tracks_count=("total_tracks", "nunique"),
    explicit_count=("is_explicit", "nunique")
).reset_index()

# Create individual conflict flags
for column in metadata_columns:
    flag_column = column + "_conflict"

    conflict_map = (
        grouped[column]
        .nunique()
        .gt(1)
    )

    df[flag_column] = (
        df["track_key"].map(conflict_map).fillna(False)
    )

# Overall conflict flag
conflict_flags = [
    "duration_ms_conflict",
    "album_type_conflict",
    "total_tracks_conflict",
    "is_explicit_conflict"
]

df["metadata_conflict_any"] = df[conflict_flags].any(axis=1)

# Keep only tracks with at least one conflict
conflicts = conflict_summary[
    (conflict_summary["duration_count"] > 1) |
    (conflict_summary["album_type_count"] > 1) |
    (conflict_summary["total_tracks_count"] > 1) |
    (conflict_summary["explicit_count"] > 1)
].copy()

conflicts.to_csv(CONFLICT_FILE, index=False)

# ==========================================
# 5. VALIDATION CHECKS
# ==========================================

print("\n--- TRACK IDENTIFICATION ---")
print("Unique Track Keys:", df["track_key"].nunique())
print("Metadata Conflict Groups:", len(conflicts))
print("Rows with Metadata Conflicts:", df["metadata_conflict_any"].sum())

print("\n--- DUPLICATE CHECK ---")

duplicate_track_rows = df.duplicated(
    subset=["date", "track_key"],
    keep=False
).sum()

print("Duplicate Date-Track Rows:", duplicate_track_rows)

# ==========================================
# 6. DAILY SNAPSHOT VALIDATION
# ==========================================

daily_report = df.groupby("date").agg(
    total_records=("track_key", "size"),
    unique_tracks=("track_key", "nunique"),
    unique_positions=("position", "nunique"),
    minimum_position=("position", "min"),
    maximum_position=("position", "max")
).reset_index()

daily_report["valid_snapshot"] = (
    (daily_report["total_records"] == 50) &
    (daily_report["unique_tracks"] == 50) &
    (daily_report["unique_positions"] == 50) &
    (daily_report["minimum_position"] == 1) &
    (daily_report["maximum_position"] == 50)
)

daily_report.to_csv(DAILY_REPORT_FILE, index=False)

print("\n--- DAILY VALIDATION ---")
print("Total Snapshots:", len(daily_report))
print("Valid Snapshots:", daily_report["valid_snapshot"].sum())
print("Invalid Snapshots:", (~daily_report["valid_snapshot"]).sum())

# ==========================================
# 7. SAVE ANALYSIS-READY DATASET
# ==========================================

# Save dates in ISO format for easier analysis
df["date"] = df["date"].dt.strftime("%Y-%m-%d")

df.to_csv(OUTPUT_FILE, index=False)

print("\n========== PREPARATION COMPLETED ==========")
print("Final Shape:", df.shape)
print("Remaining Missing Dates:", df["date"].isna().sum())
print("Analysis Dataset:", OUTPUT_FILE)
print("Metadata Conflict Report:", CONFLICT_FILE)
print("Daily Validation Report:", DAILY_REPORT_FILE)
