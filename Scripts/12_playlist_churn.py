
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "analysis_data" /
    "daily_entry_exit_summary.csv"
)

OUTPUT_DIR = BASE_DIR / "analysis_data"
REPORT_DIR = BASE_DIR / "validation_reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

DAILY_OUTPUT = OUTPUT_DIR / "playlist_stability_daily.csv"
MONTHLY_OUTPUT = OUTPUT_DIR / "playlist_churn_monthly.csv"
CHURN_REPORT = REPORT_DIR / "playlist_churn_summary.csv"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])
df["previous_snapshot_date"] = pd.to_datetime(
    df["previous_snapshot_date"]
)

print("\n========== PLAYLIST CHURN ANALYSIS ==========")
print("Snapshot Comparisons:", len(df))

# ==========================================
# 3. CALCULATE DAILY STABILITY METRICS
# ==========================================

df["retention_rate"] = (
    df["retained_tracks"] / 50
) * 100

df["stability_index"] = df["retention_rate"]

df["turnover_rate"] = (
    df["new_entries"] / 50
) * 100

df["churn_intensity"] = (
    (df["new_entries"] + df["exits"]) / 100
) * 100

# ==========================================
# 4. CLASSIFY CHURN LEVEL
# ==========================================

def classify_churn(rate):

    if rate < 2:
        return "Very Low"

    elif rate < 6:
        return "Low"

    elif rate < 12:
        return "Moderate"

    elif rate < 25:
        return "High"

    else:
        return "Very High"


df["churn_category"] = df["turnover_rate"].apply(
    classify_churn
)

# ==========================================
# 5. MONTHLY CHURN ANALYSIS
# ==========================================

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly = (
    df.groupby("month")
    .agg(
        snapshot_comparisons=("date", "count"),
        total_entries=("new_entries", "sum"),
        total_exits=("exits", "sum"),
        average_retained_tracks=("retained_tracks", "mean"),
        average_retention_rate=("retention_rate", "mean"),
        average_turnover_rate=("turnover_rate", "mean"),
        maximum_turnover_rate=("turnover_rate", "max")
    )
    .reset_index()
)

monthly["monthly_churn_rate"] = (
    monthly["total_entries"] /
    (monthly["snapshot_comparisons"] * 50)
) * 100

monthly["monthly_stability_index"] = (
    monthly["average_retention_rate"]
)

# ==========================================
# 6. HIGH AND LOW CHURN PERIODS
# ==========================================

highest_churn = df.nlargest(
    10, "turnover_rate"
)[
    [
        "date",
        "previous_snapshot_date",
        "new_entries",
        "exits",
        "retained_tracks",
        "turnover_rate",
        "churn_category"
    ]
]

lowest_churn = df.nsmallest(
    10, "turnover_rate"
)[
    [
        "date",
        "previous_snapshot_date",
        "new_entries",
        "exits",
        "retained_tracks",
        "turnover_rate",
        "churn_category"
    ]
]

# ==========================================
# 7. OVERALL SUMMARY
# ==========================================

overall_summary = pd.DataFrame({
    "metric": [
        "Total Snapshot Comparisons",
        "Total Entries",
        "Total Exits",
        "Average Entries Per Comparison",
        "Average Retained Tracks",
        "Average Retention Rate",
        "Average Turnover Rate",
        "Average Churn Intensity",
        "Maximum Turnover Rate",
        "Minimum Turnover Rate"
    ],
    "value": [
        len(df),
        df["new_entries"].sum(),
        df["exits"].sum(),
        df["new_entries"].mean(),
        df["retained_tracks"].mean(),
        df["retention_rate"].mean(),
        df["turnover_rate"].mean(),
        df["churn_intensity"].mean(),
        df["turnover_rate"].max(),
        df["turnover_rate"].min()
    ]
})

# ==========================================
# 8. CHURN CATEGORY DISTRIBUTION
# ==========================================

category_summary = (
    df["churn_category"]
    .value_counts()
    .rename_axis("churn_category")
    .reset_index(name="comparison_count")
)

category_summary["percentage"] = (
    category_summary["comparison_count"] /
    len(df)
) * 100

# ==========================================
# 9. VALIDATION
# ==========================================

print("\n--- VALIDATION ---")

print(
    "Entry and Exit Totals Equal:",
    df["new_entries"].sum() == df["exits"].sum()
)

print(
    "Retention and Stability Equal:",
    df["retention_rate"].equals(df["stability_index"])
)

print(
    "Turnover Rate Within 0-100:",
    df["turnover_rate"].between(0, 100).all()
)

print(
    "Monthly Comparison Total:",
    monthly["snapshot_comparisons"].sum()
)

print(
    "Category Comparison Total:",
    category_summary["comparison_count"].sum()
)

# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n--- OVERALL CHURN SUMMARY ---")
print(overall_summary.round(2).to_string(index=False))

print("\n--- CHURN CATEGORY DISTRIBUTION ---")
print(category_summary.round(2).to_string(index=False))

print("\n--- MONTHLY CHURN ANALYSIS ---")
print(monthly.round(2).to_string(index=False))

print("\n--- TOP 10 HIGHEST CHURN COMPARISONS ---")
print(highest_churn.to_string(index=False))

print("\n--- TOP 10 LOWEST CHURN COMPARISONS ---")
print(lowest_churn.to_string(index=False))

# ==========================================
# 11. SAVE OUTPUT FILES
# ==========================================

df["date"] = df["date"].dt.strftime("%Y-%m-%d")
df["previous_snapshot_date"] = (
    df["previous_snapshot_date"].dt.strftime("%Y-%m-%d")
)

highest_churn["date"] = pd.to_datetime(
    highest_churn["date"]
).dt.strftime("%Y-%m-%d")

highest_churn["previous_snapshot_date"] = pd.to_datetime(
    highest_churn["previous_snapshot_date"]
).dt.strftime("%Y-%m-%d")

lowest_churn["date"] = pd.to_datetime(
    lowest_churn["date"]
).dt.strftime("%Y-%m-%d")

lowest_churn["previous_snapshot_date"] = pd.to_datetime(
    lowest_churn["previous_snapshot_date"]
).dt.strftime("%Y-%m-%d")

monthly.to_csv(MONTHLY_OUTPUT, index=False)
df.to_csv(DAILY_OUTPUT, index=False)

overall_summary.to_csv(
    CHURN_REPORT,
    index=False
)

print("\n========== CHURN ANALYSIS COMPLETED ==========")
print("Daily Stability:", DAILY_OUTPUT)
print("Monthly Churn:", MONTHLY_OUTPUT)
print("Overall Churn Report:", CHURN_REPORT)
