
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

DAILY_OUTPUT = OUTPUT_DIR / "daily_entry_exit_summary.csv"
ENTRY_OUTPUT = OUTPUT_DIR / "track_entry_summary.csv"
EXIT_OUTPUT = OUTPUT_DIR / "track_exit_summary.csv"
EVENT_OUTPUT = OUTPUT_DIR / "entry_exit_events.csv"
VALIDATION_OUTPUT = REPORT_DIR / "entry_exit_validation.csv"

# ==========================================
# 2. LOAD AND SORT DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(
    df["date"],
    format="%Y-%m-%d"
)

df = df.sort_values(["date", "position"])

dates = sorted(df["date"].unique())

print("\n========== ENTRY AND EXIT ANALYSIS ==========")
print("Total Snapshots:", len(dates))

# ==========================================
# 3. CREATE DAILY TRACK SETS
# ==========================================

daily_tracks = {
    date: set(group["track_key"])
    for date, group in df.groupby("date")
}

# ==========================================
# 4. COMPARE CONSECUTIVE SNAPSHOTS
# ==========================================

events = []
daily_results = []

for i in range(1, len(dates)):

    previous_date = dates[i - 1]
    current_date = dates[i]

    previous_tracks = daily_tracks[previous_date]
    current_tracks = daily_tracks[current_date]

    entered_tracks = current_tracks - previous_tracks
    exited_tracks = previous_tracks - current_tracks
    retained_tracks = current_tracks & previous_tracks

    daily_results.append({
        "date": current_date,
        "previous_snapshot_date": previous_date,
        "new_entries": len(entered_tracks),
        "exits": len(exited_tracks),
        "retained_tracks": len(retained_tracks),
        "entry_rate": len(entered_tracks) / 50 * 100,
        "exit_rate": len(exited_tracks) / 50 * 100,
        "turnover_rate": len(entered_tracks) / 50 * 100
    })

    for track in entered_tracks:
        row = df[
            (df["date"] == current_date) &
            (df["track_key"] == track)
        ].iloc[0]

        events.append({
            "date": current_date,
            "previous_snapshot_date": previous_date,
            "track_key": track,
            "song": row["song"],
            "artist": row["artist"],
            "event": "Entry",
            "position": row["position"]
        })

    for track in exited_tracks:
        row = df[
            (df["date"] == previous_date) &
            (df["track_key"] == track)
        ].iloc[0]

        events.append({
            "date": current_date,
            "previous_snapshot_date": previous_date,
            "track_key": track,
            "song": row["song"],
            "artist": row["artist"],
            "event": "Exit",
            "position": row["position"]
        })

# ==========================================
# 5. CONVERT TO DATAFRAMES
# ==========================================

daily_summary = pd.DataFrame(daily_results)
event_data = pd.DataFrame(events)

# ==========================================
# 6. TRACK-LEVEL ENTRY SUMMARY
# ==========================================

entry_summary = (
    event_data[event_data["event"] == "Entry"]
    .groupby(["track_key", "song", "artist"])
    .agg(
        total_entries=("event", "count"),
        first_entry_date=("date", "min"),
        last_entry_date=("date", "max")
    )
    .reset_index()
    .sort_values("total_entries", ascending=False)
)

# ==========================================
# 7. TRACK-LEVEL EXIT SUMMARY
# ==========================================

exit_summary = (
    event_data[event_data["event"] == "Exit"]
    .groupby(["track_key", "song", "artist"])
    .agg(
        total_exits=("event", "count"),
        first_exit_date=("date", "min"),
        last_exit_date=("date", "max")
    )
    .reset_index()
    .sort_values("total_exits", ascending=False)
)

# ==========================================
# 8. VALIDATION
# ==========================================

validation = pd.DataFrame({
    "metric": [
        "Total Snapshots",
        "Snapshot Comparisons",
        "Total Entry Events",
        "Total Exit Events",
        "Comparisons With Equal Entries And Exits",
        "Maximum Daily Entries",
        "Maximum Daily Exits"
    ],
    "value": [
        len(dates),
        len(daily_summary),
        len(event_data[event_data["event"] == "Entry"]),
        len(event_data[event_data["event"] == "Exit"]),
        (
            daily_summary["new_entries"] ==
            daily_summary["exits"]
        ).sum(),
        daily_summary["new_entries"].max(),
        daily_summary["exits"].max()
    ]
})

print("\n--- VALIDATION ---")
print(validation.to_string(index=False))

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n--- OVERALL ENTRY AND EXIT SUMMARY ---")

print(
    daily_summary[
        ["new_entries", "exits", "retained_tracks",
         "entry_rate", "exit_rate"]
    ].describe().round(2)
)

print("\n--- TOP 10 TRACKS BY ENTRY EVENTS ---")

if not entry_summary.empty:
    print(entry_summary.head(10).to_string(index=False))
else:
    print("No entry events found.")

print("\n--- TOP 10 TRACKS BY EXIT EVENTS ---")

if not exit_summary.empty:
    print(exit_summary.head(10).to_string(index=False))
else:
    print("No exit events found.")

# ==========================================
# 10. SAVE OUTPUT FILES
# ==========================================

daily_summary["date"] = pd.to_datetime(
    daily_summary["date"]
).dt.strftime("%Y-%m-%d")

daily_summary["previous_snapshot_date"] = pd.to_datetime(
    daily_summary["previous_snapshot_date"]
).dt.strftime("%Y-%m-%d")

event_data["date"] = pd.to_datetime(
    event_data["date"]
).dt.strftime("%Y-%m-%d")

event_data["previous_snapshot_date"] = pd.to_datetime(
    event_data["previous_snapshot_date"]
).dt.strftime("%Y-%m-%d")

for summary in [entry_summary, exit_summary]:
    for column in summary.columns:
        if column.endswith("_date"):
            summary[column] = pd.to_datetime(
                summary[column]
            ).dt.strftime("%Y-%m-%d")

daily_summary.to_csv(DAILY_OUTPUT, index=False)
entry_summary.to_csv(ENTRY_OUTPUT, index=False)
exit_summary.to_csv(EXIT_OUTPUT, index=False)
event_data.to_csv(EVENT_OUTPUT, index=False)
validation.to_csv(VALIDATION_OUTPUT, index=False)

print("\n========== ENTRY AND EXIT ANALYSIS COMPLETED ==========")
print("Daily Summary:", DAILY_OUTPUT)
print("Track Entry Summary:", ENTRY_OUTPUT)
print("Track Exit Summary:", EXIT_OUTPUT)
print("Entry Exit Events:", EVENT_OUTPUT)
print("Validation Report:", VALIDATION_OUTPUT)
