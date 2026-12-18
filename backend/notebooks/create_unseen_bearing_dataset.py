
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "paderborn" / "processed"

MANIFEST_FILE = (
    DATA_DIR / "new_paderborn_resampled_12k" /
    "new_paderborn_resampled_manifest.csv"
)

OUTPUT_DIR = DATA_DIR / "unseen_bearing_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 2048
STEP_SIZE = 1024
RANDOM_SEED = 42

# Read the validated resampled recordings.
manifest = pd.read_csv(MANIFEST_FILE)

# Select the 290 recordings.
manifest = manifest[
    manifest["condition"].isin(["K002", "K003", "KA03", "KI03"])
].copy()

# Assign binary labels.
labels = {
    "K002": 0,
    "K003": 0,
    "KA03": 1,
    "KI03": 1,
}

manifest["label"] = manifest["condition"].map(labels)

# Split K002 recordings by recording ID, not by windows.
k002_ids = sorted(
    manifest.loc[
        manifest["condition"] == "K002",
        "recording_id"
    ].unique()
)

rng = np.random.default_rng(RANDOM_SEED)
shuffled_ids = rng.permutation(k002_ids)

# 50 recordings for healthy-reference fitting.
# 26 separate recordings for threshold calibration.
fit_ids = set(shuffled_ids[:50])
calibration_ids = set(shuffled_ids[50:])

def assign_split(row):
    if row["condition"] == "K002":
        if row["recording_id"] in fit_ids:
            return "healthy_reference_fit"
        return "healthy_threshold_calibration"

    return "unseen_target_test"


manifest["split"] = manifest.apply(assign_split, axis=1)

print("\nUNSEEN-BEARING RECORDING SPLIT")
print("=" * 65)
print(
    manifest.groupby(["condition", "split"])
    .size()
    .to_string()
)

all_windows = []
metadata = []

for row in manifest.itertuples(index=False):

    signal = np.load(row.output_file)

    window_number = 0

    for start in range(
        0,
        len(signal) - WINDOW_SIZE + 1,
        STEP_SIZE
    ):
        end = start + WINDOW_SIZE

        window = signal[start:end].astype(np.float32)

        mean = float(window.mean())
        std = float(window.std())

        if std < 1e-8:
            continue

        # Same per-window normalization used earlier.
        window = (window - mean) / std

        all_windows.append(window)

        metadata.append({
            "window_id": f"{row.recording_id}_{window_number}",
            "recording_id": row.recording_id,
            "condition": row.condition,
            "label": int(row.label),
            "split": row.split,
            "start_sample": start,
            "end_sample": end,
            "start_time_s": start / 12000,
            "end_time_s": end / 12000,
        })

        window_number += 1

X_signal = np.asarray(all_windows, dtype=np.float32)
metadata_df = pd.DataFrame(metadata)

# Save windows and metadata.
np.savez_compressed(
    OUTPUT_DIR / "unseen_bearing_windows.npz",
    X_signal=X_signal
)

metadata_df.to_csv(
    OUTPUT_DIR / "unseen_bearing_metadata.csv",
    index=False
)

# Verify no recording appears in multiple splits.
split_counts = (
    metadata_df.groupby("recording_id")["split"].nunique()
)

assert split_counts.max() == 1, "Recording leakage detected!"

print("\nWINDOW DATASET SUMMARY")
print("=" * 65)
print("Total recordings:", manifest["recording_id"].nunique())
print("Total windows:", len(X_signal))
print("Window array shape:", X_signal.shape)

print("\nWindows by split:")
print(metadata_df["split"].value_counts())

print("\nWindows by condition:")
print(metadata_df["condition"].value_counts())

print("\nWindows by split and condition:")
print(
    metadata_df.groupby(["split", "condition"])
    .size()
    .to_string()
)

print("\nRecording overlap check: PASSED")

print("\nSaved:")
print(OUTPUT_DIR / "unseen_bearing_windows.npz")
print(OUTPUT_DIR / "unseen_bearing_metadata.csv")

print("\nUNSEEN-BEARING DATASET CREATION COMPLETED")
