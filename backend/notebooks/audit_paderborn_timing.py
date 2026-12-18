
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = "data/paderborn/raw"
OUTPUT = "data/paderborn/processed/timing_audit.csv"

NOMINAL_FS = 64000
NOMINAL_DT = 1 / NOMINAL_FS

def audit_recording(file_path):
    try:
        data = sio.loadmat(file_path, simplify_cells=True)

        main_key = next(
            k for k in data if not k.startswith("__")
        )
        main = data[main_key]

        # Find vibration channel
        vibration = None
        for channel in main["Y"]:
            if channel["Name"] == "vibration_1":
                vibration = np.asarray(
                    channel["Data"], dtype=np.float64
                ).flatten()
                x_index = int(channel["XIndex"])
                break

        if vibration is None:
            raise ValueError("vibration_1 not found")

        # XIndex is MATLAB 1-based
        time_axis = np.asarray(
            main["X"][x_index - 1]["Data"],
            dtype=np.float64
        ).flatten()

        if len(vibration) != len(time_axis):
            raise ValueError("Signal/time-axis length mismatch")

        dt = np.diff(time_axis)

        if np.any(dt <= 0):
            raise ValueError("Non-increasing timestamps")

        bad = np.abs(dt - NOMINAL_DT) > 0.05 * NOMINAL_DT

        median_fs = 1 / np.median(dt)
        bad_fraction = np.mean(bad)

        # A preliminary screening rule, not an automatic exclusion
        status = (
            "REVIEW"
            if len(vibration) < 250000
            or len(vibration) > 260000
            or bad_fraction >= 0.001
            or abs(median_fs - NOMINAL_FS) / NOMINAL_FS > 0.02
            else "PASS"
        )

        return {
            "file": os.path.basename(file_path),
            "folder": os.path.basename(
                os.path.dirname(os.path.dirname(file_path))
            ),
            "n_samples": len(vibration),
            "median_fs": median_fs,
            "bad_intervals": int(np.sum(bad)),
            "bad_fraction": bad_fraction,
            "status": status,
            "error": ""
        }

    except Exception as e:
        return {
            "file": os.path.basename(file_path),
            "folder": "",
            "n_samples": 0,
            "median_fs": np.nan,
            "bad_intervals": 0,
            "bad_fraction": np.nan,
            "status": "ERROR",
            "error": str(e)
        }


files = glob.glob(
    os.path.join(ROOT, "**", "*.mat"),
    recursive=True
)

print("PADERBORN TIMING AUDIT")
print("=" * 55)
print("MAT files found:", len(files))

results = []

for i, file_path in enumerate(sorted(files), start=1):
    result = audit_recording(file_path)
    results.append(result)

    if i % 20 == 0:
        print(f"Checked {i}/{len(files)} recordings")

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\nAUDIT SUMMARY")
print("=" * 55)
print("Total files:", len(df))
print("PASS:", (df["status"] == "PASS").sum())
print("REVIEW:", (df["status"] == "REVIEW").sum())
print("ERROR:", (df["status"] == "ERROR").sum())

print("\nFiles requiring review:")
print(
    df[df["status"] != "PASS"][
        ["file", "folder", "n_samples",
         "median_fs", "bad_fraction", "status", "error"]
    ].to_string(index=False)
)

print("\nSaved report:", OUTPUT)
print("TIMING AUDIT COMPLETED")
