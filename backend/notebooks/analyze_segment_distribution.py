
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio

FS = 64000
NOMINAL_DT = 1.0 / FS
TOLERANCE = 0.05

ROOT = "data/paderborn/raw"
OUTPUT = "data/paderborn/processed/all_clean_segments.csv"

files = sorted(
    glob.glob(os.path.join(ROOT, "*", "*", "*.mat"))
)

all_segments = []

for count, file_path in enumerate(files, start=1):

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
        dtype=float
    ).flatten()

    dt = np.diff(t)

    good = (
        (dt >= NOMINAL_DT * (1 - TOLERANCE)) &
        (dt <= NOMINAL_DT * (1 + TOLERANCE))
    )

    changes = np.diff(
        np.r_[False, good, False].astype(int)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0] - 1

    filename = os.path.basename(file_path)
    condition = os.path.basename(
        os.path.dirname(os.path.dirname(file_path))
    )

    for start, end in zip(starts, ends):

        start = int(start)
        end = int(end)

        duration = float(t[end + 1] - t[start])
        samples = end - start + 2

        all_segments.append({
            "file": filename,
            "condition": condition,
            "start_time_s": float(t[start]),
            "end_time_s": float(t[end + 1]),
            "duration_s": duration,
            "samples": samples
        })

    if count % 20 == 0:
        print(f"Processed {count}/{len(files)}")

df = pd.DataFrame(all_segments)

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nALL CLEAN SEGMENTS")
print("=" * 60)

print("Total recordings:", len(files))
print("Total clean segments:", len(df))

print("\nSEGMENT COUNTS BY CONDITION")

print(
    df.groupby("condition").size().to_string()
)

print("\nSEGMENTS AT LEAST 2 SECONDS BY CONDITION")

print(
    df[df["duration_s"] >= 2]
    .groupby("condition").size().to_string()
)

print("\nSEGMENTS AT LEAST 3 SECONDS BY CONDITION")

print(
    df[df["duration_s"] >= 3]
    .groupby("condition").size().to_string()
)

print("\nLONGEST SEGMENT PER CONDITION")

print(
    df.loc[
        df.groupby("condition")["duration_s"].idxmax(),
        ["condition", "file", "duration_s"]
    ].to_string(index=False)
)

print("\nSAVED:", OUTPUT)
print("ANALYSIS COMPLETED")
    