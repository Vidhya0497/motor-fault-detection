
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.resample import to_12k

DATA_DIR = PROJECT_ROOT / "data" / "paderborn"
SUMMARY_FILE = DATA_DIR / "processed" / "new_paderborn_recording_summary.csv"
OUTPUT_DIR = DATA_DIR / "processed" / "new_paderborn_resampling_pilot"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GROUPS = ["K002", "K003", "KA03", "KI03"]


def get_vibration_and_time(file_path):
    mat = loadmat(file_path, simplify_cells=True)

    main_keys = [k for k in mat if not k.startswith("__")]
    if not main_keys:
        raise ValueError("No main MATLAB data structure found")

    main = mat[main_keys[0]]

    channels = main["Y"]

    if isinstance(channels, dict):
        channels = [channels]

    vibration = None

    for channel in channels:
        if isinstance(channel, dict) and channel.get("Name") == "vibration_1":
            vibration = channel
            break

    if vibration is None:
        raise ValueError("vibration_1 channel not found")

    signal = np.asarray(
        vibration["Data"], dtype=np.float64
    ).flatten()

    # MATLAB XIndex is one-based.
    x_index = int(vibration["XIndex"])

    time_axes = main["X"]
    time_axis = time_axes[x_index - 1]

    # The actual time values are inside the dictionary's Data field.
    time = np.asarray(
        time_axis["Data"], dtype=np.float64
    ).flatten()

    if len(signal) != len(time):
        raise ValueError(
            f"Signal/time length mismatch: {len(signal)} vs {len(time)}"
        )

    return time, signal


summary = pd.read_csv(SUMMARY_FILE)

print("\nNEW PADERBORN RESAMPLING PILOT")
print("=" * 65)

results = []

for group in GROUPS:

    eligible = summary[
        (summary["condition"] == group)
        & (summary["longest_clean_duration_s"] >= 2.0)
    ]

    if eligible.empty:
        print(f"\n{group}: No eligible recording found")
        continue

    row = eligible.iloc[0]

    file_name = row["file"]
    recording_id = row["recording_id"]

    file_path = (
        DATA_DIR / "raw" / group / group / file_name
    )

    print(f"\nGroup: {group}")
    print(f"Recording: {recording_id}")

    time, signal = get_vibration_and_time(file_path)

    start = int(row["longest_start_sample"])
    end = int(row["longest_end_sample"])

    clean_time = time[start:end]
    clean_signal = signal[start:end]

    if len(clean_signal) < 2:
        raise ValueError("Selected clean segment is too short")

    resampled = to_12k(clean_time, clean_signal)

    output_file = OUTPUT_DIR / f"{recording_id}.npy"
    np.save(output_file, resampled)

    duration = len(resampled) / 12000

    print(f"Original clean samples: {len(clean_signal)}")
    print(f"Resampled samples: {len(resampled)}")
    print(f"Resampled duration: {duration:.3f} seconds")
    print(f"Minimum: {resampled.min():.5f}")
    print(f"Maximum: {resampled.max():.5f}")
    print(f"Standard deviation: {resampled.std():.5f}")
    print(f"Saved: {output_file}")

    results.append({
        "condition": group,
        "recording_id": recording_id,
        "original_samples": len(clean_signal),
        "resampled_samples": len(resampled),
        "duration_s": duration,
        "output_file": str(output_file),
    })


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "pilot_manifest.csv",
    index=False
)

print("\n" + "=" * 65)
print("PILOT SUMMARY")

if not results_df.empty:
    print(results_df.to_string(index=False))

print("\nPilot manifest saved.")
