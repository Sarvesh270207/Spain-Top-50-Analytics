
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "cleaned_data" / "Spain_Top50_Cleaned.csv"

# ==========================================
# 2. LOAD CLEANED DATA
# ==========================================

df = pd.read_csv(
    DATA_FILE,
    parse_dates=["date"],
    date_format="%d-%m-%Y"
)

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# ==========================================
# 3. BASIC DATASET INFORMATION
# ==========================================

print("\n--- DATASET OVERVIEW ---")

print("Shape:", df.shape)
print("Unique Dates:", df["date"].nunique())
print("Unique Songs:", df["song"].nunique())
print("Unique Artists:", df["artist"].nunique())

# ==========================================
# 4. NUMERICAL SUMMARY
# ==========================================

print("\n--- NUMERICAL SUMMARY ---")

print(
    df[
        ["position", "popularity", "duration_ms", "total_tracks"]
    ].describe().round(2)
)

# ==========================================
# 5. SONG AND ARTIST ANALYSIS
# ==========================================

print("\n--- TOP 10 MOST FREQUENT SONGS ---")

song_frequency = (
    df.groupby(["song", "artist"])
    .size()
    .sort_values(ascending=False)
    .head(10)
)

print(song_frequency)

print("\n--- TOP 10 MOST FREQUENT ARTISTS ---")

artist_frequency = (
    df.groupby("artist")
    .size()
    .sort_values(ascending=False)
    .head(10)
)

print(artist_frequency)

# ==========================================
# 6. ALBUM TYPE DISTRIBUTION
# ==========================================

print("\n--- ALBUM TYPE DISTRIBUTION ---")

print(df["album_type"].value_counts())

print("\nAlbum Type Percentage:")

print(
    (df["album_type"].value_counts(normalize=True) * 100).round(2)
)

# ==========================================
# 7. EXPLICIT CONTENT DISTRIBUTION
# ==========================================

print("\n--- EXPLICIT CONTENT DISTRIBUTION ---")

print(df["is_explicit"].value_counts())

print("\nExplicit Content Percentage:")

print(
    (df["is_explicit"].value_counts(normalize=True) * 100).round(2)
)

# ==========================================
# 8. POPULARITY ANALYSIS
# ==========================================

print("\n--- POPULARITY BY ALBUM TYPE ---")

print(
    df.groupby("album_type")["popularity"]
    .agg(["mean", "median", "min", "max"])
    .round(2)
)

print("\n--- POPULARITY BY EXPLICIT STATUS ---")

print(
    df.groupby("is_explicit")["popularity"]
    .agg(["mean", "median", "min", "max"])
    .round(2)
)

# ==========================================
# 9. DURATION ANALYSIS
# ==========================================

df["duration_minutes"] = df["duration_ms"] / 60000

print("\n--- SONG DURATION ---")

print(df["duration_minutes"].describe().round(2))

# ==========================================
# 10. COMPLETION
# ==========================================

print("\n========== EDA OVERVIEW COMPLETED ==========")
