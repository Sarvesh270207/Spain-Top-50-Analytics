
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "analysis_data" /
    "Spain_Top50_Analysis_Ready.csv"
)

OUTPUT_DIR = BASE_DIR / "analysis_data"
REPORT_DIR = BASE_DIR / "validation_reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "song_lifecycle_summary.csv"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"],
    format="%Y-%m-%d"
)

print("\n========== SONG LIFECYCLE ANALYSIS ==========")
print("Dataset Shape:", df.shape)

# ==========================================
# 3. SORT DATA
# ==========================================

df = df.sort_values(
    ["track_key", "date", "position"]
).reset_index(drop=True)

# ==========================================
# 4. CALCULATE LIFECYCLE METRICS
# ==========================================

lifecycle = df.groupby("track_key").agg(
    song=("song", "first"),
    artist=("artist", "first"),
    entry_date=("date", "min"),
    last_seen_date=("date", "max"),
    observed_chart_days=("date", "nunique"),
    peak_position=("position", "min"),
    average_position=("position", "mean"),
    average_popularity=("popularity", "mean"),
    metadata_conflict=("metadata_conflict_any", "max")
).reset_index()

# ==========================================
# 5. CALCULATE PEAK DATE
# ==========================================

peak_dates = (
    df[df["position"] == df.groupby("track_key")["position"].transform("min")]
    .groupby("track_key")["date"]
    .min()
    .reset_index()
    .rename(columns={"date": "peak_date"})
)

lifecycle = lifecycle.merge(
    peak_dates,
    on="track_key",
    how="left"
)

# ==========================================
# 6. CALCULATE TIME METRICS
# ==========================================

lifecycle["calendar_span_days"] = (
    lifecycle["last_seen_date"] -
    lifecycle["entry_date"]
).dt.days + 1

lifecycle["days_to_peak"] = (
    lifecycle["peak_date"] -
    lifecycle["entry_date"]
).dt.days

# ==========================================
# 7. CALCULATE POSITION DISTRIBUTION
# ==========================================

lifecycle["observed_days_percentage"] = (
    lifecycle["observed_chart_days"] /
    lifecycle["calendar_span_days"]
) * 100

# ==========================================
# 8. VALIDATION
# ==========================================

print("\n--- LIFECYCLE VALIDATION ---")

print("Unique Tracks:", lifecycle["track_key"].nunique())
print("Missing Entry Dates:", lifecycle["entry_date"].isna().sum())
print("Missing Last Seen Dates:", lifecycle["last_seen_date"].isna().sum())
print("Missing Peak Dates:", lifecycle["peak_date"].isna().sum())
print("Invalid Days to Peak:", (lifecycle["days_to_peak"] < 0).sum())

print(
    "Tracks with Observed Days Greater Than Calendar Span:",
    (lifecycle["observed_chart_days"] >
     lifecycle["calendar_span_days"]).sum()
)

# ==========================================
# 9. DISPLAY SUMMARY
# ==========================================

print("\n--- LIFECYCLE SUMMARY ---")

print(
    lifecycle[
        [
            "observed_chart_days",
            "calendar_span_days",
            "peak_position",
            "days_to_peak",
            "average_position"
        ]
    ].describe().round(2)
)

print("\n--- TOP 10 LONGEST OBSERVED TRACKS ---")

print(
    lifecycle.sort_values(
        "observed_chart_days",
        ascending=False
    )[
        [
            "song",
            "artist",
            "entry_date",
            "last_seen_date",
            "observed_chart_days",
            "calendar_span_days",
            "peak_position"
        ]
    ].head(10).to_string(index=False)
)

# ==========================================
# 10. SAVE OUTPUT
# ==========================================

lifecycle["entry_date"] = lifecycle["entry_date"].dt.strftime("%Y-%m-%d")
lifecycle["last_seen_date"] = lifecycle["last_seen_date"].dt.strftime("%Y-%m-%d")
lifecycle["peak_date"] = lifecycle["peak_date"].dt.strftime("%Y-%m-%d")

lifecycle.to_csv(OUTPUT_FILE, index=False)

print("\n========== LIFECYCLE ANALYSIS COMPLETED ==========")
print("Final Lifecycle Records:", len(lifecycle))
print("Output:", OUTPUT_FILE)
