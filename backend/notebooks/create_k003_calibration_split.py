
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]

METADATA_FILE = (
    PROJECT
    / "data/paderborn/processed/unseen_bearing_evaluation/"
    / "unseen_bearing_metadata.csv"
)

OUTPUT_FILE = (
    PROJECT
    / "data/paderborn/processed/unseen_bearing_evaluation/"
    / "k003_calibration_split.csv"
)

SEED = 42
CALIBRATION_FRACTION = 0.30

metadata = pd.read_csv(METADATA_FILE)

# Select K003 healthy recordings
k003 = metadata[
    (metadata["condition"] == "K003")
    & (metadata["label"] == 0)
].copy()

recordings = sorted(k003["recording_id"].unique())

print("K003 healthy recordings:", len(recordings))

# Shuffle recording IDs reproducibly
rng = np.random.default_rng(SEED)
rng.shuffle(recordings)

calibration_count = int(
    round(len(recordings) * CALIBRATION_FRACTION)
)

calibration_recordings = set(
    recordings[:calibration_count]
)

# Assign each window according to its original recording
k003["k003_role"] = np.where(
    k003["recording_id"].isin(calibration_recordings),
    "target_healthy_calibration",
    "final_healthy_test"
)

# Keep only the recording-level assignments
assignments = (
    k003[["recording_id", "k003_role"]]
    .drop_duplicates()
)

assert assignments["recording_id"].is_unique

# Verify no recording appears in both groups
cal_ids = set(
    assignments.loc[
        assignments["k003_role"] == "target_healthy_calibration",
        "recording_id"
    ]
)

test_ids = set(
    assignments.loc[
        assignments["k003_role"] == "final_healthy_test",
        "recording_id"
    ]
)

assert cal_ids.isdisjoint(test_ids)

assignments.to_csv(OUTPUT_FILE, index=False)

print("\nK003 RECORDING SPLIT")
print("=" * 55)

print("Calibration recordings:", len(cal_ids))
print("Final healthy test recordings:", len(test_ids))

print("\nCalibration windows:",
      (k003["k003_role"] == "target_healthy_calibration").sum())

print("Final healthy test windows:",
      (k003["k003_role"] == "final_healthy_test").sum())

print("\nRecording overlap:", len(cal_ids & test_ids))
print("Saved:", OUTPUT_FILE)
print("\nK003 CALIBRATION SPLIT COMPLETED")
