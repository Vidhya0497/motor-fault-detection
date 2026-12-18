
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = "data/paderborn/raw"
OUTPUT = "data/paderborn/processed/final_timing_quality_audit.csv"

NOMINAL_DT = 1 / 64000
TOLERANCE = 0.05

files = glob.glob(
    os.path.join(ROOT, "**", "*.mat"),
    recursive=True
)

results = []

def longest_true_run(mask):
    padded = np.r_[False, mask, False]
    changes = np.diff(padded.astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    if len(starts) == 0:
        return 0, None, None

    lengths = ends - starts
    i = np.argmax(lengths)

    return int(lengths[i]), int(starts[i]), int(ends[i] - 1)

print("FINAL TIMING QUALITY AUDIT")
print("=" * 65)
print("Files found:", len(files))

for count, file_path in enumerate(files, start=1):

    try:
        data = sio.loadmat(
            file_path,
            simplify_cells=True
        )

        main_key = next(
            k for k in data if not k.startswith("__")
        )

        main = data[main_key]

        channel = next(
            ch for ch in main["Y"]
            if ch["Name"] == "vibration_1"
        )

        vibration = np.asarray(
            channel["Data"],
            dtype=np.float64
        ).flatten()

        x_index = int(channel["XIndex"])

        time_axis = np.asarray(
            main["X"][x_index - 1]["Data"],
            dtype=np.float64
        ).flatten()

        if len(vibration) != len(time_axis):
            raise ValueError("Signal/time length mismatch")

        dt = np.diff(time_axis)

        bad = (
            np.abs(dt - NOMINAL_DT)
            > TOLERANCE * NOMINAL_DT
        )

        max_run, run_start, run_end = longest_true_run(bad)

        duration = time_axis[-1] - time_axis[0]

        results.append({
            "file": os.path.basename(file_path),
            "path": file_path,
            "samples": len(vibration),
            "duration_seconds": duration,
            "fs_from_duration": (len(time_axis) - 1) / duration,
            "bad_interval_count": int(np.sum(bad)),
            "bad_fraction": float(np.mean(bad)),
            "longest_bad_run": max_run,
            "run_start_index": run_start,
            "run_end_index": run_end,
            "run_duration_seconds": (
                float(time_axis[run_end + 1] - time_axis[run_start])
                if run_start is not None else 0.0
            ),
            "minimum_interval": float(np.min(dt)),
            "maximum_interval": float(np.max(dt)),
            "status": "REVIEW" if np.any(bad) else "PASS"
        })

    except Exception as exc:
        results.append({
            "file": os.path.basename(file_path),
            "path": file_path,
            "status": "ERROR",
            "error": str(exc)
        })

    if count % 20 == 0:
        print(f"Processed {count}/{len(files)}")

df = pd.DataFrame(results)

os.makedirs(
    os.path.dirname(OUTPUT),
    exist_ok=True
)

df.to_csv(OUTPUT, index=False)

print("\nAUDIT SUMMARY")
print("=" * 65)
print(df["status"].value_counts(dropna=False))

valid = df[df["status"] != "ERROR"].copy()

print("\nTOP 20 RECORDINGS BY LONGEST IRREGULAR INTERVAL RUN")
print(
    valid.sort_values(
        "longest_bad_run",
        ascending=False
    )[
        [
            "file",
            "samples",
            "bad_fraction",
            "longest_bad_run",
            "run_duration_seconds",
            "fs_from_duration"
        ]
    ].head(20).to_string(index=False)
)

print("\nSaved:", OUTPUT)
print("FINAL TIMING AUDIT COMPLETED")
