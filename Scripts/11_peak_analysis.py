
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

LIFECYCLE_FILE = (
    BASE_DIR / "analysis_data" /
    "song_lifecycle_summary.csv"
)

OUTPUT_DIR = BASE_DIR / "analysis_data"
REPORT_DIR = BASE_DIR / "validation_reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

PEAK_DISTRIBUTION_FILE = OUTPUT_DIR / "peak_position_distribution.csv"
PEAK_GROUP_FILE = OUTPUT_DIR / "peak_performance_summary.csv"
PEAK_TOP_TRACKS_FILE = OUTPUT_DIR / "top_peak_tracks.csv"
CORRELATION_FILE = REPORT_DIR / "peak_longevity_correlation.csv"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(LIFECYCLE_FILE)

print("\n========== PEAK POSITION ANALYSIS ==========")
print("Dataset Shape:", df.shape)

# ==========================================
# 3. PEAK POSITION DISTRIBUTION
# ==========================================

peak_distribution = (
    df.groupby("peak_position")
    .agg(
        track_count=("track_key", "nunique")
    )
    .reset_index()
    .sort_values("peak_position")
)

peak_distribution["percentage"] = (
    peak_distribution["track_count"] /
    df["track_key"].nunique()
) * 100

peak_distribution.to_csv(
    PEAK_DISTRIBUTION_FILE,
    index=False
)

# ==========================================
# 4. PEAK PERFORMANCE GROUPS
# ==========================================

def classify_peak(position):

    if position == 1:
        return "Number 1"

    elif position <= 10:
        return "Top 10"

    elif position <= 25:
        return "Top 11-25"

    else:
        return "Top 26-50"


df["peak_category"] = df["peak_position"].apply(
    classify_peak
)

peak_summary = (
    df.groupby("peak_category")
    .agg(
        track_count=("track_key", "nunique"),
        average_days_to_peak=("days_to_peak", "mean"),
        median_days_to_peak=("days_to_peak", "median"),
        average_observed_days=("observed_chart_days", "mean"),
        median_observed_days=("observed_chart_days", "median")
    )
    .reset_index()
)

peak_summary["percentage"] = (
    peak_summary["track_count"] /
    df["track_key"].nunique()
) * 100

peak_summary.to_csv(
    PEAK_GROUP_FILE,
    index=False
)

# ==========================================
# 5. TIME-TO-PEAK ANALYSIS
# ==========================================

time_summary = df["days_to_peak"].describe()

print("\n--- TIME TO PEAK SUMMARY ---")
print(time_summary.round(2))

print("\n--- TIME TO PEAK BY PEAK CATEGORY ---")

print(
    peak_summary[
        [
            "peak_category",
            "track_count",
            "percentage",
            "average_days_to_peak",
            "median_days_to_peak"
        ]
    ].round(2).to_string(index=False)
)

# ==========================================
# 6. TOP TRACKS
# ==========================================

top_tracks = (
    df.sort_values(
        ["peak_position", "days_to_peak", "observed_chart_days"],
        ascending=[True, True, False]
    )
    [
        [
            "song",
            "artist",
            "peak_position",
            "peak_date",
            "days_to_peak",
            "observed_chart_days",
            "calendar_span_days"
        ]
    ]
    .head(20)
)

top_tracks.to_csv(
    PEAK_TOP_TRACKS_FILE,
    index=False
)

print("\n--- TOP 20 PEAK-PERFORMING TRACKS ---")
print(top_tracks.to_string(index=False))

# ==========================================
# 7. TOP 10 AND NUMBER 1 COUNTS
# ==========================================

top_10_count = (df["peak_position"] <= 10).sum()
number_1_count = (df["peak_position"] == 1).sum()

print("\n--- KEY PEAK METRICS ---")
print("Tracks reaching Top 10:", top_10_count)
print("Tracks reaching Number 1:", number_1_count)

print(
    "Top 10 Percentage:",
    round(top_10_count / len(df) * 100, 2), "%"
)

print(
    "Number 1 Percentage:",
    round(number_1_count / len(df) * 100, 2), "%"
)

# ==========================================
# 8. PEAK POSITION AND LONGEVITY
# ==========================================

correlation = df[
    [
        "peak_position",
        "days_to_peak",
        "observed_chart_days",
        "calendar_span_days",
        "average_position"
    ]
].corr(method="pearson")

print("\n--- CORRELATION MATRIX ---")
print(correlation.round(3))

correlation.to_csv(CORRELATION_FILE)

# ==========================================
# 9. VALIDATION
# ==========================================

print("\n--- VALIDATION ---")

print("Total Tracks:", len(df))
print("Missing Peak Positions:", df["peak_position"].isna().sum())
print("Peak Position Below 1:", (df["peak_position"] < 1).sum())
print("Peak Position Above 50:", (df["peak_position"] > 50).sum())
print("Negative Days to Peak:", (df["days_to_peak"] < 0).sum())

print(
    "Peak Distribution Total:",
    peak_distribution["track_count"].sum()
)

print(
    "Peak Category Total:",
    peak_summary["track_count"].sum()
)

# ==========================================
# 10. SAVE SUMMARY
# ==========================================

print("\n========== PEAK ANALYSIS COMPLETED ==========")

print("Peak Distribution:", PEAK_DISTRIBUTION_FILE)
print("Peak Performance Summary:", PEAK_GROUP_FILE)
print("Top Peak Tracks:", PEAK_TOP_TRACKS_FILE)
print("Correlation Report:", CORRELATION_FILE)
