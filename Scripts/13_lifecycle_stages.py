
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "analysis_data" / "Spain_Top50_Analysis_Ready.csv"
OUTPUT_DIR = BASE_DIR / "analysis_data"
REPORT_DIR = BASE_DIR / "validation_reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n========== LIFECYCLE STAGE ANALYSIS ==========\n")

df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

# Convert date column
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Check required columns
required_columns = [
    "date",
    "position",
    "track_key",
    "popularity"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Remove rows with invalid dates or track keys
df = df.dropna(subset=["date", "track_key"]).copy()

# Ensure position is numeric
df["position"] = pd.to_numeric(
    df["position"], errors="coerce"
)

df = df.dropna(subset=["position"]).copy()

df["position"] = df["position"].astype(int)


# ==========================================
# 3. SORT DATA
# ==========================================

df = df.sort_values(
    ["track_key", "date"]
).reset_index(drop=True)


# ==========================================
# 4. CALCULATE TRACK AGE
# ==========================================

# First observed appearance of each track
df["first_appearance_date"] = (
    df.groupby("track_key")["date"]
    .transform("min")
)

# Days since first observed appearance
df["days_since_first_appearance"] = (
    df["date"] - df["first_appearance_date"]
).dt.days


# ==========================================
# 5. PREVIOUS OBSERVED POSITION
# ==========================================

# Previous chart position where the track was observed
df["previous_observed_position"] = (
    df.groupby("track_key")["position"].shift(1)
)

# Previous date where the track was observed
df["previous_observation_date"] = (
    df.groupby("track_key")["date"].shift(1)
)

# Days between consecutive observations of the same track
df["days_since_previous_observation"] = (
    df["date"] - df["previous_observation_date"]
).dt.days

# Position movement:
# Positive = rank worsened
# Negative = rank improved
df["position_change"] = (
    df["position"] - df["previous_observed_position"]
)


# ==========================================
# 6. LIFECYCLE STAGE CLASSIFICATION
# ==========================================

def classify_lifecycle(row):

    age = row["days_since_first_appearance"]
    position = row["position"]
    previous_position = row["previous_observed_position"]

    # Stage 1: New Entry
    if age <= 7:
        return "New Entry"

    # Stage 2: Peak
    # Track is currently in the Top 10
    elif position <= 10:
        return "Peak"

    # Stage 3: Growth
    # Lower position number means better ranking
    elif pd.notna(previous_position) and position < previous_position:
        return "Growth"

    # Stage 4: Decline
    # Track has moved to a worse chart position
    elif pd.notna(previous_position) and position > previous_position:
        return "Decline"

    # Stage 5: Decline
    # Track remains in the lower chart positions
    elif position >= 36:
        return "Decline"

    # Stage 6: Mature
    # Stable or unchanged position in the middle chart range
    else:
        return "Mature"


df["lifecycle_stage"] = df.apply(
    classify_lifecycle,
    axis=1
)


# ==========================================
# 7. LIFECYCLE STAGE SUMMARY
# ==========================================

stage_order = [
    "New Entry",
    "Growth",
    "Peak",
    "Mature",
    "Decline"
]

stage_summary = (
    df.groupby("lifecycle_stage")
    .agg(
        total_observations=("track_key", "count"),
        unique_tracks=("track_key", "nunique"),
        average_position=("position", "mean"),
        average_popularity=("popularity", "mean"),
        average_track_age=("days_since_first_appearance", "mean")
    )
    .reindex(stage_order)
    .reset_index()
)

stage_summary["percentage"] = (
    stage_summary["total_observations"]
    / len(df) * 100
)

stage_summary = stage_summary.round(2)


# ==========================================
# 8. MONTHLY LIFECYCLE DISTRIBUTION
# ==========================================

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly_summary = (
    df.groupby(["month", "lifecycle_stage"])
    .size()
    .reset_index(name="observations")
)

monthly_summary["percentage"] = (
    monthly_summary["observations"]
    / monthly_summary.groupby("month")["observations"].transform("sum")
    * 100
)

monthly_summary["percentage"] = (
    monthly_summary["percentage"].round(2)
)


# ==========================================
# 9. VALIDATION
# ==========================================

validation = []

validation.append({
    "metric": "Total Observations",
    "value": len(df)
})

validation.append({
    "metric": "Unique Tracks",
    "value": df["track_key"].nunique()
})

validation.append({
    "metric": "Missing Lifecycle Stages",
    "value": df["lifecycle_stage"].isna().sum()
})

validation.append({
    "metric": "Missing Track Age",
    "value": df["days_since_first_appearance"].isna().sum()
})

validation.append({
    "metric": "Invalid Negative Track Age",
    "value": (df["days_since_first_appearance"] < 0).sum()
})

validation.append({
    "metric": "Invalid Chart Positions",
    "value": (~df["position"].between(1, 50)).sum()
})

validation.append({
    "metric": "Stage Counts Equal Total Observations",
    "value": stage_summary["total_observations"].sum() == len(df)
})

validation.append({
    "metric": "All Five Stages Present",
    "value": set(df["lifecycle_stage"].unique()) == set(stage_order)
})

validation_df = pd.DataFrame(validation)


# ==========================================
# 10. SAVE OUTPUT FILES
# ==========================================

# Complete observation-level dataset
df.to_csv(
    OUTPUT_DIR / "song_lifecycle_stages.csv",
    index=False
)

# Overall stage summary
stage_summary.to_csv(
    OUTPUT_DIR / "lifecycle_stage_summary.csv",
    index=False
)

# Monthly stage distribution
monthly_summary.to_csv(
    OUTPUT_DIR / "lifecycle_stage_monthly.csv",
    index=False
)

# Validation report
validation_df.to_csv(
    REPORT_DIR / "lifecycle_stage_validation.csv",
    index=False
)


# ==========================================
# 11. DISPLAY RESULTS
# ==========================================

print("\n--- LIFECYCLE STAGE DISTRIBUTION ---\n")
print(stage_summary.to_string(index=False))

print("\n--- MONTHLY LIFECYCLE DISTRIBUTION ---\n")
print(monthly_summary.head(20).to_string(index=False))

print("\n--- VALIDATION REPORT ---\n")
print(validation_df.to_string(index=False))

print("\n--- OUTPUT FILES ---")
print("1. song_lifecycle_stages.csv")
print("2. lifecycle_stage_summary.csv")
print("3. lifecycle_stage_monthly.csv")
print("4. lifecycle_stage_validation.csv")

print("\n========== ANALYSIS COMPLETED ==========\n")
