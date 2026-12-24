
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "cleaned_data" / "Spain_Top50_Cleaned.csv"

df = pd.read_csv(DATA_FILE)

print("\n========== ENTITY CONSISTENCY CHECK ==========")

# ==========================================
# 2. ARTIST NAME VARIATIONS
# ==========================================

df["artist_normalized"] = df["artist"].str.strip().str.lower()

artist_variations = (
    df.groupby("artist_normalized")["artist"]
    .unique()
)

artist_variations = artist_variations[
    artist_variations.apply(len) > 1
]

print("\n--- POSSIBLE ARTIST NAME VARIATIONS ---")

if len(artist_variations) == 0:
    print("No artist name variations found.")
else:
    for normalized_name, variants in artist_variations.items():
        print(normalized_name, ":", list(variants))

# ==========================================
# 3. SONG TITLE VARIATIONS
# ==========================================

df["song_normalized"] = df["song"].str.strip().str.lower()

song_variations = (
    df.groupby("song_normalized")["song"]
    .unique()
)

song_variations = song_variations[
    song_variations.apply(len) > 1
]

print("\n--- POSSIBLE SONG TITLE VARIATIONS ---")

if len(song_variations) == 0:
    print("No song title variations found.")
else:
    for normalized_name, variants in song_variations.items():
        print(normalized_name, ":", list(variants))

# ==========================================
# 4. SONG-ARTIST METADATA CONSISTENCY
# ==========================================

metadata_columns = [
    "duration_ms",
    "album_type",
    "total_tracks",
    "is_explicit"
]

metadata_check = (
    df.groupby(["song", "artist"])[metadata_columns]
    .nunique()
)

inconsistent_metadata = metadata_check[
    (metadata_check > 1).any(axis=1)
]

print("\n--- SONG-ARTIST METADATA CHECK ---")

print("Unique Song-Artist Pairs:",
      df.groupby(["song", "artist"]).ngroups)

print("Pairs with inconsistent metadata:",
      len(inconsistent_metadata))

if len(inconsistent_metadata) > 0:
    print("\nInconsistent Metadata Details:")
    print(inconsistent_metadata.head(20))

# ==========================================
# 5. SONG TITLE SHARED BY MULTIPLE ARTISTS
# ==========================================

artists_per_song = (
    df.groupby("song")["artist"]
    .nunique()
)

shared_titles = artists_per_song[artists_per_song > 1]

print("\n--- SONG TITLES ASSOCIATED WITH MULTIPLE ARTISTS ---")

print("Count:", len(shared_titles))

print(shared_titles.head(20))

# ==========================================
# 6. COMPLETION
# ==========================================

print("\n========== CONSISTENCY CHECK COMPLETED ==========")
