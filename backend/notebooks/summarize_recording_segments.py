
import pandas as pd

# Input: all continuous clean segments identified earlier
INPUT = "data/paderborn/processed/all_clean_segments.csv"

# Output: one longest clean segment per original recording
OUTPUT = "data/paderborn/processed/recording_level_segment_summary.csv"

# Load segment information
df = pd.read_csv(INPUT)

if df.empty:
    raise ValueError("The clean-segment CSV is empty.")

required_columns = {
    "file",
    "condition",
    "duration_s",
    "start_time_s",
    "end_time_s"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Keep the longest clean segment from each original recording.
best = (
    df.sort_values("duration_s", ascending=False)
      .drop_duplicates(subset=["file"])
      .copy()
)

print("\nRECORDING-LEVEL CLEAN SEGMENT SUMMARY")
print("=" * 65)

print("Original recordings represented:", len(best))

# Check the number of recordings meeting each duration threshold.
thresholds = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.8]

for threshold in thresholds:

    selected = best[best["duration_s"] >= threshold]

    counts = (
        selected.groupby("condition")["file"]
        .nunique()
    )

    print(f"\nRecordings with at least {threshold:.1f} seconds:")

    for condition in ["K001", "KA01", "KI01"]:
        print(f"{condition}: {counts.get(condition, 0)}")

    print("TOTAL:", selected["file"].nunique())

# Show duration statistics for each condition.
print("\nLONGEST SEGMENT DURATION BY CONDITION")
print("=" * 65)

print(
    best.groupby("condition")["duration_s"]
        .describe()
        .round(3)
        .to_string()
)

# Show recordings with less than 2 seconds available.
print("\nRECORDINGS WITH LESS THAN 2 SECONDS")
print("=" * 65)

short_recordings = best[best["duration_s"] < 2]

if short_recordings.empty:
    print("None")
else:
    print(
        short_recordings[
            ["file", "condition", "duration_s"]
        ].to_string(index=False)
    )

# Save the recording-level summary.
best.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)
print("SUMMARY COMPLETED")
