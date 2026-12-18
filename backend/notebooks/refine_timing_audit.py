
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = "data/paderborn/raw"
OUTPUT = "data/paderborn/processed/detailed_timing_audit.csv"

NOMINAL_FS = 64000
NOMINAL_DT = 1 / NOMINAL_FS

files = sorted(
    glob.glob(os.path.join(ROOT, "**", "*.mat"), recursive=True)
)

results = []

print("DETAILED PADERBORN TIMING AUDIT")
print("=" * 60)

for i, file_path in enumerate(files, start=1):
    try:
        data = sio.loadmat(file_path, simplify_cells=True)
        main_key = next(k for k in data if not k.startswith("__"))
        main = data[main_key]

        vibration_channel = next(
            ch for ch in main["Y"]
            if ch["Name"] == "vibration_1"
        )

        vibration = np.asarray(
            vibration_channel["Data"], dtype=np.float64
        ).flatten()

        x_index = int(vibration_channel["XIndex"])

        time_axis = np.asarray(
            main["X"][x_index - 1]["Data"],
            dtype=np.float64
        ).flatten()

        if len(vibration) != len(time_axis):
            raise ValueError("Signal/time-axis length mismatch")

        dt = np.diff(time_axis)

        if np.any(dt <= 0):
            raise ValueError("Non-increasing timestamps")

        duration = time_axis[-1] - time_axis[0]

        results.append({
            "file": os.path.basename(file_path),
            "folder": os.path.basename(
                os.path.dirname(os.path.dirname(file_path))
            ),
            "n_samples": len(vibration),
            "duration_seconds": duration,
            "fs_from_duration": (len(time_axis) - 1) / duration,
            "median_fs": 1 / np.median(dt),
            "mean_dt": np.mean(dt),
            "min_dt": np.min(dt),
            "max_dt": np.max(dt),
            "bad_intervals": int(
                np.sum(np.abs(dt - NOMINAL_DT) > 0.05 * NOMINAL_DT)
            ),
            "bad_fraction": np.mean(
                np.abs(dt - NOMINAL_DT) > 0.05 * NOMINAL_DT
            ),
            "error": ""
        })

    except Exception as e:
        results.append({
            "file": os.path.basename(file_path),
            "folder": "",
            "error": str(e)
        })

    if i % 20 == 0:
        print(f"Processed {i}/{len(files)}")

df = pd.DataFrame(results)

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nDETAILED AUDIT SUMMARY")
print("=" * 60)

print("Total recordings:", len(df))
print("Errors:", df["error"].ne("").sum())

print("\nRecordings with bad_fraction above 0.1%:")
print(
    df[
        (df["bad_fraction"] > 0.001) &
        (df["error"] == "")
    ][
        ["file", "n_samples", "duration_seconds",
         "fs_from_duration", "median_fs", "bad_fraction"]
    ].to_string(index=False)
)

print("\nRecordings with more than 260000 samples:")
print(
    df[df["n_samples"] > 260000][
        ["file", "n_samples", "duration_seconds",
         "fs_from_duration"]
    ].to_string(index=False)
)

print("\nSampling rate from total duration:")
print(df["fs_from_duration"].describe())

print("\nSaved:", OUTPUT)
print("DETAILED AUDIT COMPLETED")
