
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "cleaned_data" / "Spain_Top50_Cleaned.csv"

OUTPUT_DIR = BASE_DIR / "validation_reports"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "metadata_inconsistencies.csv"

df = pd.read_csv(DATA_FILE)

print("\n========== METADATA INVESTIGATION ==========")

# ==========================================
# 2. CREATE NORMALIZED IDENTIFIERS
# ==========================================

df["song_key"] = (
    df["song"].str.strip().str.lower()
)

df["artist_key"] = (
    df["artist"].str.strip().str.lower()
)

# ==========================================
# 3. CHECK METADATA VARIATIONS
# ==========================================

metadata_columns = [
    "duration_ms",
    "album_type",
    "total_tracks",
    "is_explicit"
]

grouped = df.groupby(["song_key", "artist_key"])

summary = grouped.agg(
    original_song_names=("song", lambda x: " | ".join(sorted(x.unique()))),
    original_artist_names=("artist", lambda x: " | ".join(sorted(x.unique()))),
    duration_values=("duration_ms", lambda x: " | ".join(map(str, sorted(x.unique())))),
    album_type_values=("album_type", lambda x: " | ".join(sorted(x.unique()))),
    total_tracks_values=("total_tracks", lambda x: " | ".join(map(str, sorted(x.unique())))),
    explicit_values=("is_explicit", lambda x: " | ".join(map(str, sorted(x.unique())))),
    duration_count=("duration_ms", "nunique"),
    album_type_count=("album_type", "nunique"),
    total_tracks_count=("total_tracks", "nunique"),
    explicit_count=("is_explicit", "nunique"),
    observations=("song", "size")
).reset_index()

# ==========================================
# 4. FILTER INCONSISTENT GROUPS
# ==========================================

count_columns = [
    "duration_count",
    "album_type_count",
    "total_tracks_count",
    "explicit_count"
]

inconsistent = summary[
    (summary[count_columns] > 1).any(axis=1)
].copy()

print("\n--- INVESTIGATION SUMMARY ---")

print("Normalized Song-Artist Pairs:", len(summary))
print("Inconsistent Pairs:", len(inconsistent))

print("\n--- INCONSISTENCIES BY FIELD ---")

for column in count_columns:
    print(
        column,
        ":",
        (inconsistent[column] > 1).sum()
    )

# ==========================================
# 5. DISPLAY DETAILS
# ==========================================

print("\n--- INCONSISTENT RECORD DETAILS ---")

for _, row in inconsistent.iterrows():

    print("\nSong:", row["original_song_names"])
    print("Artist:", row["original_artist_names"])
    print("Observations:", row["observations"])

    print("Duration:", row["duration_values"])
    print("Album Type:", row["album_type_values"])
    print("Total Tracks:", row["total_tracks_values"])
    print("Explicit:", row["explicit_values"])

# ==========================================
# 6. SAVE REPORT
# ==========================================

inconsistent.to_csv(OUTPUT_FILE, index=False)

print("\nInvestigation report saved:")
print(OUTPUT_FILE)

print("\n========== INVESTIGATION COMPLETED ==========")
