

import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "dataset" / "Atlantic_Spain.csv"

OUTPUT_DIR = BASE_DIR / "cleaned_data"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Spain_Top50_Cleaned.csv"

# ==========================================
# 2. LOAD ORIGINAL DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

print("\n========== DATA CLEANING ==========")

print("Original Shape:", df.shape)

# ==========================================
# 3. DATE CONVERSION
# ==========================================

df["date"] = pd.to_datetime(
    df["date"],
    format="%d-%m-%Y",
    errors="raise"
)

# ==========================================
# 4. REMOVE EXACT DUPLICATES
# ==========================================

before_duplicates = len(df)

df = df.drop_duplicates()

removed_duplicates = before_duplicates - len(df)

print("\nExact Duplicate Rows Removed:",
      removed_duplicates)

# ==========================================
# 5. REMOVE ABNORMAL SNAPSHOT
# ==========================================

abnormal_date = pd.Timestamp("2025-03-01")

before_anomaly = len(df)

df = df[df["date"] != abnormal_date].copy()

removed_anomaly_rows = before_anomaly - len(df)

print("Abnormal Date:", abnormal_date.date())

print("Rows Removed from Abnormal Date:",
      removed_anomaly_rows)

# ==========================================
# 6. TEXT STANDARDIZATION
# ==========================================

text_columns = [
    "song",
    "artist",
    "album_type",
    "album_cover_url"
]

for column in text_columns:
    df[column] = df[column].str.strip()

df["album_type"] = df["album_type"].str.lower()

# ==========================================
# 7. SORT DATA
# ==========================================

df = df.sort_values(
    ["date", "position"]
).reset_index(drop=True)

# ==========================================
# 8. FINAL VALIDATION
# ==========================================

print("\n========== CLEANED DATA SUMMARY ==========")

print("Final Shape:", df.shape)

print("Remaining Duplicates:",
      df.duplicated().sum())

print("Missing Values:",
      df.isnull().sum().sum())

daily_counts = df.groupby("date").size()

print("Dates with exactly 50 records:",
      (daily_counts == 50).sum())

print("Dates with abnormal records:",
      (daily_counts != 50).sum())

print("Unique Dates:", df["date"].nunique())

# ==========================================
# 9. SAVE CLEANED DATA
# ==========================================

df["date"] = df["date"].dt.strftime("%d-%m-%Y")

df.to_csv(OUTPUT_FILE, index=False)

print("\nCleaned Dataset Saved Successfully!")

print("Output:", OUTPUT_FILE)

print("\n========== CLEANING COMPLETED ==========")
