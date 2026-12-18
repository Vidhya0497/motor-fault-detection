
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.resample import to_12k

DATA_DIR = PROJECT_ROOT / "data" / "paderborn"

SUMMARY_FILE = (
    DATA_DIR / "processed" /
    "new_paderborn_recording_summary.csv"
)

OUTPUT_DIR = (
    DATA_DIR / "processed" /
    "new_paderborn_resampled_12k"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_DURATION = 2.0
TARGET_FS = 12000


def get_vibration_and_time(file_path):
    mat = loadmat(file_path, simplify_cells=True)

    main_keys = [k for k in mat if not k.startswith("__")]
    if not main_keys:
        raise ValueError("No main MATLAB structure found")

    main = mat[main_keys[0]]

    channels = main["Y"]
    if isinstance(channels, dict):
        channels = [channels]

    vibration = None

    for channel in channels:
        if (
            isinstance(channel, dict)
            and channel.get("Name") == "vibration_1"
        ):
            vibration = channel
            break

    if vibration is None:
        raise ValueError("vibration_1 not found")

    signal = np.asarray(
        vibration["Data"], dtype=np.float64
    ).flatten()

    x_index = int(vibration["XIndex"])
    time_axis = main["X"][x_index - 1]

    time = np.asarray(
        time_axis["Data"], dtype=np.float64
    ).flatten()

    if len(signal) != len(time):
        raise ValueError("Signal/time length mismatch")

    return time, signal


summary = pd.read_csv(SUMMARY_FILE)

eligible = summary[
    summary["longest_clean_duration_s"] >= MIN_DURATION
].copy()

print("\nNEW PADERBORN BATCH RESAMPLING")
print("=" * 70)
print("Eligible recordings:", len(eligible))
print("Groups:", eligible["condition"].value_counts().to_dict())

success_records = []
error_records = []

for index, row in enumerate(
    eligible.itertuples(index=False), start=1
):
    group = row.condition
    file_name = row.file
    recording_id = row.recording_id

    file_path = (
        DATA_DIR / "raw" / group / group / file_name
    )

    try:
        time, signal = get_vibration_and_time(file_path)

        start = int(row.longest_start_sample)
        end = int(row.longest_end_sample)

        clean_time = time[start:end]
        clean_signal = signal[start:end]

        if len(clean_signal) < 2:
            raise ValueError("Clean segment too short")

        resampled = to_12k(clean_time, clean_signal)

        if not np.all(np.isfinite(resampled)):
            raise ValueError("Non-finite resampled values")

        output_file = OUTPUT_DIR / f"{recording_id}.npy"
        np.save(output_file, resampled)

        duration = len(resampled) / TARGET_FS

        success_records.append({
            "condition": group,
            "file": file_name,
            "recording_id": recording_id,
            "original_samples": len(clean_signal),
            "resampled_samples": len(resampled),
            "duration_s": duration,
            "sampling_rate": TARGET_FS,
            "output_file": str(output_file),
        })

    except Exception as exc:
        error_records.append({
            "condition": group,
            "file": file_name,
            "recording_id": recording_id,
            "error": str(exc),
        })

    if index % 25 == 0 or index == len(eligible):
        print(
            f"Processed {index}/{len(eligible)} | "
            f"Success: {len(success_records)} | "
            f"Errors: {len(error_records)}"
        )


manifest = pd.DataFrame(success_records)
errors = pd.DataFrame(error_records)

manifest.to_csv(
    OUTPUT_DIR / "new_paderborn_resampled_manifest.csv",
    index=False
)

errors.to_csv(
    OUTPUT_DIR / "new_paderborn_resampling_errors.csv",
    index=False
)

print("\n" + "=" * 70)
print("BATCH RESAMPLING SUMMARY")
print("=" * 70)

print("Eligible:", len(eligible))
print("Successful:", len(success_records))
print("Errors:", len(error_records))

if not manifest.empty:
    print("\nSuccessful recordings by group:")
    print(manifest.groupby("condition").size())

    print("\nDuration summary:")
    print(
        manifest.groupby("condition")["duration_s"]
        .agg(["count", "min", "mean", "max"])
        .round(3)
    )

print("\nSaved manifest:", OUTPUT_DIR)
print("Saved error report:", OUTPUT_DIR)
print("\nBATCH RESAMPLING COMPLETED")
