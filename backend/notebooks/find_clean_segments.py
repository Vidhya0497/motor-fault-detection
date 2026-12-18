
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio

FS = 64000
NOMINAL_DT = 1.0 / FS
TOLERANCE = 0.05

ROOT = "data/paderborn/raw"
OUTPUT = "data/paderborn/processed/clean_segment_report.csv"

results = []

files = glob.glob(
    os.path.join(ROOT, "*", "*", "*.mat")
)

print("CLEAN SEGMENT ANALYSIS")
print("=" * 65)
print("Recordings found:", len(files))

for count, file_path in enumerate(sorted(files), start=1):

    try:
        data = sio.loadmat(file_path, simplify_cells=True)

        main_key = next(
            k for k in data if not k.startswith("__")
        )
        main = data[main_key]

        channel = next(
            ch for ch in main["Y"]
            if ch["Name"] == "vibration_1"
        )

        x_index = int(channel["XIndex"])

        t = np.asarray(
            main["X"][x_index - 1]["Data"],
            dtype=np.float64
        ).flatten()

        if len(t) < 2:
            raise ValueError("Insufficient timestamps")

        dt = np.diff(t)

        # Accept intervals within 5% of nominal 64 kHz.
        good = (
            (dt >= NOMINAL_DT * (1 - TOLERANCE)) &
            (dt <= NOMINAL_DT * (1 + TOLERANCE))
        )

        # Find continuous runs of acceptable intervals.
        changes = np.diff(
            np.r_[False, good, False].astype(int)
        )

        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0] - 1

        if len(starts) == 0:
            best_duration = 0.0
            best_samples = 0
            start_time = np.nan
            end_time = np.nan
        else:
            durations = [
                t[end + 1] - t[start]
                for start, end in zip(starts, ends)
            ]

            best = int(np.argmax(durations))

            best_start = int(starts[best])
            best_end = int(ends[best])

            best_duration = float(durations[best])
            best_samples = best_end - best_start + 2

            start_time = float(t[best_start])
            end_time = float(t[best_end + 1])

        results.append({
            "file": os.path.basename(file_path),
            "condition_folder": os.path.basename(
                os.path.dirname(os.path.dirname(file_path))
            ),
            "total_samples": len(t),
            "total_duration_s": float(t[-1] - t[0]),
            "longest_clean_duration_s": best_duration,
            "longest_clean_samples": best_samples,
            "clean_start_time_s": start_time,
            "clean_end_time_s": end_time,
            "good_interval_fraction": float(np.mean(good)),
            "error": ""
        })

    except Exception as e:
        results.append({
            "file": os.path.basename(file_path),
            "condition_folder": "",
            "total_samples": 0,
            "total_duration_s": np.nan,
            "longest_clean_duration_s": 0.0,
            "longest_clean_samples": 0,
            "clean_start_time_s": np.nan,
            "clean_end_time_s": np.nan,
            "good_interval_fraction": 0.0,
            "error": str(e)
        })

    if count % 20 == 0:
        print(f"Processed {count}/{len(files)}")

df = pd.DataFrame(results)

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nSUMMARY")
print("=" * 65)

print("Total recordings:", len(df))
print("Errors:", (df["error"] != "").sum())

print("\nLONGEST CLEAN SEGMENT DURATION:")
print(df["longest_clean_duration_s"].describe())

print("\nRECORDINGS BY CLEAN SEGMENT DURATION:")

print("At least 3.8 seconds:",
      (df["longest_clean_duration_s"] >= 3.8).sum())

print("At least 3.0 seconds:",
      (df["longest_clean_duration_s"] >= 3.0).sum())

print("At least 2.0 seconds:",
      (df["longest_clean_duration_s"] >= 2.0).sum())

print("Less than 2.0 seconds:",
      (df["longest_clean_duration_s"] < 2.0).sum())

print("\n20 RECORDINGS WITH SHORTEST CLEAN SEGMENTS:")

print(
    df.sort_values("longest_clean_duration_s")[
        [
            "file",
            "longest_clean_duration_s",
            "clean_start_time_s",
            "clean_end_time_s",
            "good_interval_fraction"
        ]
    ].head(20).to_string(index=False)
)

print("\nSaved:", OUTPUT)
print("ANALYSIS COMPLETED")
