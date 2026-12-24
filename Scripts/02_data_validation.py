
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "dataset" / "Atlantic_Spain.csv"

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(
    df["date"],
    format="%d-%m-%Y",
    errors="coerce"
)

print("\n========== DATA VALIDATION ==========")

# ==========================================
# 2. DAILY RECORD COUNT
# ==========================================

print("\n--- DAILY RECORD COUNT ---")

daily_counts = df.groupby("date").size()

print("Dates with exactly 50 records:",
      (daily_counts == 50).sum())

print("Dates with abnormal records:",
      (daily_counts != 50).sum())

print("\nAbnormal Dates:")
print(daily_counts[daily_counts != 50])

# ==========================================
# 3. DUPLICATE CHECKS
# ==========================================

print("\n--- DUPLICATE CHECKS ---")

print("Full duplicate rows:",
      df.duplicated().sum())

print("Duplicate date-position pairs:",
      df.duplicated(["date", "position"]).sum())

print("Duplicate date-song-artist pairs:",
      df.duplicated(
          ["date", "song", "artist"]
      ).sum())

# ==========================================
# 4. POSITION VALIDATION
# ==========================================

print("\n--- POSITION VALIDATION ---")

invalid_positions = df[
    ~df["position"].between(1, 50)
]

print("Invalid positions:", len(invalid_positions))

daily_position_counts = df.groupby("date")["position"].nunique()

print("Dates with 50 unique positions:",
      (daily_position_counts == 50).sum())

# ==========================================
# 5. DATE CONTINUITY
# ==========================================

print("\n--- DATE CONTINUITY ---")

observed_dates = pd.DatetimeIndex(
    df["date"].dropna().unique()
).sort_values()

all_dates = pd.date_range(
    start=observed_dates.min(),
    end=observed_dates.max(),
    freq="D"
)

missing_dates = all_dates.difference(observed_dates)

print("Expected calendar dates:", len(all_dates))
print("Observed dates:", len(observed_dates))
print("Missing dates:", len(missing_dates))

print("\nMissing Date List:")
for date in missing_dates:
    print(date.strftime("%d-%m-%Y"))

# ==========================================
# 6. VALUE VALIDATION
# ==========================================

print("\n--- VALUE VALIDATION ---")

print("Popularity outside 0-100:",
      (~df["popularity"].between(0, 100)).sum())

print("Non-positive duration:",
      (df["duration_ms"] <= 0).sum())

print("Non-positive total tracks:",
      (df["total_tracks"] <= 0).sum())

print("Invalid album types:",
      (~df["album_type"].isin(["single", "album"])).sum())

print("Invalid explicit flags:",
      (~df["is_explicit"].isin([True, False])).sum())

# ==========================================
# 7. UNIQUE VALUES
# ==========================================

print("\n--- UNIQUE VALUES ---")

print("Unique Songs:", df["song"].nunique())
print("Unique Artists:", df["artist"].nunique())

print("\nAlbum Types:")
print(df["album_type"].value_counts())

print("\nExplicit Content:")
print(df["is_explicit"].value_counts())

# ==========================================
# 8. ABNORMAL DATE DETAILS
# ==========================================

print("\n--- ABNORMAL DATE INVESTIGATION ---")

for date, count in daily_counts[daily_counts != 50].items():

    abnormal_day = df[df["date"] == date]

    print("\nDate:", date.strftime("%d-%m-%Y"))
    print("Total Records:", count)

    print("Unique Positions:",
          abnormal_day["position"].nunique())

    print("Exact Duplicate Rows:",
          abnormal_day.duplicated().sum())

    print("\nRepeated Positions:")
    repeated = abnormal_day[
        abnormal_day.duplicated(
            ["position"], keep=False
        )
    ]

    print(
        repeated[
            ["position", "song", "artist", "popularity"]
        ].sort_values("position").to_string(index=False)
    )

# ==========================================
# 9. SAVE VALIDATION REPORT
# ==========================================

REPORT_DIR = BASE_DIR / "validation_reports"
REPORT_DIR.mkdir(exist_ok=True)

daily_counts.rename("record_count").to_csv(
    REPORT_DIR / "daily_record_counts.csv"
)

print("\n========== VALIDATION COMPLETED ==========")
