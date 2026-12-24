
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "analysis_data"
OUTPUT_DIR = BASE_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n========== VISUALIZATION DEVELOPMENT ==========\n")


# ==========================================
# 2. LOAD DATASETS
# ==========================================

lifecycle = pd.read_csv(DATA_DIR / "song_lifecycle_summary.csv")
daily = pd.read_csv(DATA_DIR / "daily_entry_exit_summary.csv")
monthly_churn = pd.read_csv(DATA_DIR / "playlist_churn_monthly.csv")
stages = pd.read_csv(DATA_DIR / "song_lifecycle_stages.csv")
explicit = pd.read_csv(DATA_DIR / "explicit_performance_summary.csv")
album = pd.read_csv(DATA_DIR / "album_single_performance_summary.csv")
duration = pd.read_csv(DATA_DIR / "duration_category_summary.csv")
album_size = pd.read_csv(DATA_DIR / "album_size_summary.csv")
popularity = pd.read_csv(DATA_DIR / "popularity_category_summary.csv")
peak = pd.read_csv(DATA_DIR / "peak_position_distribution.csv")

print("All datasets loaded successfully.")


# ==========================================
# 3. HELPER FUNCTION
# ==========================================

def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print("Saved:", filename)


def create_bar_chart(
    df, x, y, title, xlabel, ylabel,
    filename, figsize=(10, 6), rotation=0
):
    plt.figure(figsize=figsize)

    sns.barplot(
        data=df,
        x=x,
        y=y,
        errorbar=None
    )

    plt.title(title, fontsize=14)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation)

    save_chart(filename)


# ==========================================
# 4. SONG LIFECYCLE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=lifecycle,
    x="observed_chart_days",
    bins=30,
    kde=True
)

plt.title("Distribution of Song Chart Longevity")
plt.xlabel("Observed Chart Days")
plt.ylabel("Number of Tracks")

save_chart("01_song_lifecycle_distribution.png")


# ==========================================
# 5. TOP 15 LONGEST-RUNNING TRACKS
# ==========================================

top_tracks = lifecycle.nlargest(
    15, "observed_chart_days"
).sort_values("observed_chart_days")

plt.figure(figsize=(12, 8))

sns.barplot(
    data=top_tracks,
    x="observed_chart_days",
    y="track_key",
    errorbar=None
)

plt.title("Top 15 Tracks by Observed Chart Days")
plt.xlabel("Observed Chart Days")
plt.ylabel("Track and Artist")

save_chart("02_top_15_longest_tracks.png")


# ==========================================
# 6. DAILY ENTRIES AND EXITS
# ==========================================

daily["date"] = pd.to_datetime(daily["date"])

plt.figure(figsize=(14, 6))

plt.plot(
    daily["date"],
    daily["new_entries"],
    label="New Entries"
)

plt.plot(
    daily["date"],
    daily["exits"],
    label="Exits"
)

plt.title("Daily Playlist Entries and Exits")
plt.xlabel("Date")
plt.ylabel("Number of Tracks")
plt.legend()

save_chart("03_daily_entries_exits.png")


# ==========================================
# 7. MONTHLY PLAYLIST CHURN
# ==========================================

create_bar_chart(
    monthly_churn,
    "month",
    "monthly_churn_rate",
    "Monthly Playlist Churn Rate",
    "Month",
    "Churn Rate (%)",
    "04_monthly_playlist_churn.png",
    figsize=(14, 6),
    rotation=90
)


# ==========================================
# 8. LIFECYCLE STAGE DISTRIBUTION
# ==========================================

stage_counts = (
    stages["lifecycle_stage"]
    .value_counts()
    .reset_index()
)

stage_counts.columns = [
    "lifecycle_stage",
    "observations"
]

create_bar_chart(
    stage_counts,
    "lifecycle_stage",
    "observations",
    "Distribution of Song Lifecycle Stages",
    "Lifecycle Stage",
    "Number of Observations",
    "05_lifecycle_stage_distribution.png",
    rotation=30
)


# ==========================================
# 9. EXPLICIT VS NON-EXPLICIT
# ==========================================

create_bar_chart(
    explicit,
    "content_category",
    "average_chart_days",
    "Chart Longevity: Explicit vs Non-Explicit",
    "Content Category",
    "Average Observed Chart Days",
    "06_explicit_vs_non_explicit.png"
)


# ==========================================
# 10. ALBUM VS SINGLE
# ==========================================

create_bar_chart(
    album,
    "release_category",
    "average_chart_days",
    "Chart Longevity: Albums vs Singles",
    "Release Type",
    "Average Observed Chart Days",
    "07_album_vs_single.png"
)


# ==========================================
# 11. DURATION CATEGORY ANALYSIS
# ==========================================

create_bar_chart(
    duration,
    "duration_category",
    "average_chart_days",
    "Song Duration vs Chart Longevity",
    "Duration Category",
    "Average Observed Chart Days",
    "08_duration_vs_longevity.png",
    rotation=25
)


# ==========================================
# 12. ALBUM SIZE ANALYSIS
# ==========================================

create_bar_chart(
    album_size,
    "album_size_category",
    "average_chart_days",
    "Associated Release Track Count vs Chart Longevity",
    "Associated Release Track Count",
    "Average Observed Chart Days",
    "09_album_size_vs_longevity.png",
    rotation=25
)


# ==========================================
# 13. POPULARITY VS CHART LONGEVITY
# ==========================================

create_bar_chart(
    popularity,
    "popularity_category",
    "average_chart_days",
    "Popularity Category vs Chart Longevity",
    "Popularity Category",
    "Average Observed Chart Days",
    "10_popularity_vs_longevity.png",
    rotation=20
)


# ==========================================
# 14. PEAK POSITION DISTRIBUTION
# ==========================================

create_bar_chart(
    peak,
    "peak_position",
    "track_count",
    "Distribution of Best Chart Positions",
    "Peak Chart Position",
    "Number of Tracks",
    "11_peak_position_distribution.png",
    figsize=(12, 6)
)


# ==========================================
# 15. FINAL SUMMARY
# ==========================================

chart_files = sorted(OUTPUT_DIR.glob("*.png"))

print("\n========== VISUALIZATION SUMMARY ==========")

print("Total Charts Generated:", len(chart_files))

for file in chart_files:
    print(file.name)

if len(chart_files) >= 11:
    print("\nAll 11 visualizations are available.")
else:
    print("\nWarning: Some visualizations may not have been generated.")

print("\n========== VISUALIZATION COMPLETED ==========\n")
