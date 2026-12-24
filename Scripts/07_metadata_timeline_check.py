
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "cleaned_data" / "Spain_Top50_Cleaned.csv"

OUTPUT_DIR = BASE_DIR / "validation_reports"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(
    df["date"],
    format="%d-%m-%Y"
)

# ==========================================
# 2. NORMALIZE IDENTIFIERS
# ==========================================

df["song_key"] = df["song"].str.strip().str.lower()
df["artist_key"] = df["artist"].str.strip().str.lower()

metadata_columns = [
    "duration_ms",
    "album_type",
    "total_tracks",
    "is_explicit"
]

grouped = df.groupby(["song_key", "artist_key"])

# Find groups with inconsistent metadata
variation_counts = grouped[metadata_columns].nunique()

inconsistent_keys = variation_counts[
    (variation_counts > 1).any(axis=1)
].index

# ==========================================
# 3. EXTRACT DETAILED RECORDS
# ==========================================

inconsistent_df = (
    df.set_index(["song_key", "artist_key"])
    .loc[inconsistent_keys]
    .reset_index()
)

print("\n========== METADATA TIMELINE CHECK ==========")

print("Inconsistent Song-Artist Groups:",
      len(inconsistent_keys))

# ==========================================
# 4. SUMMARIZE METADATA COMBINATIONS
# ==========================================

summary = (
    inconsistent_df
    .groupby(
        ["song_key", "artist_key"] + metadata_columns
    )
    .agg(
        observations=("date", "size"),
        first_seen=("date", "min"),
        last_seen=("date", "max"),
        best_position=("position", "min"),
        worst_position=("position", "max")
    )
    .reset_index()
    .sort_values(["song_key", "artist_key", "first_seen"])
)

print("\n--- METADATA COMBINATIONS ---")
print("Total combinations:", len(summary))

print(summary.to_string(index=False))

# ==========================================
# 5. EXPLICIT STATUS CONFLICTS
# ==========================================

explicit_conflicts = inconsistent_df[
    inconsistent_df.duplicated(
        ["song_key", "artist_key"],
        keep=False
    )
]

explicit_conflicts = explicit_conflicts[
    explicit_conflicts["is_explicit"].isin([True, False])
]

explicit_variations = (
    explicit_conflicts
    .groupby(["song_key", "artist_key"])["is_explicit"]
    .nunique()
)

explicit_variations = explicit_variations[
    explicit_variations > 1
]

print("\n--- EXPLICIT STATUS CONFLICTS ---")
print("Number of conflicting pairs:", len(explicit_variations))

for key in explicit_variations.index:
    records = inconsistent_df[
        (inconsistent_df["song_key"] == key[0]) &
        (inconsistent_df["artist_key"] == key[1])
    ]

    print("\nSong:", records["song"].iloc[0])
    print("Artist:", records["artist"].iloc[0])

    print(
        records[
            ["date", "position", "is_explicit"]
        ].sort_values("date").to_string(index=False)
    )

# ==========================================
# 6. SAVE REPORT
# ==========================================

OUTPUT_FILE = OUTPUT_DIR / "metadata_timeline_summary.csv"

summary.to_csv(OUTPUT_FILE, index=False)

print("\nReport saved:")
print(OUTPUT_FILE)

print("\n========== TIMELINE CHECK COMPLETED ==========")
