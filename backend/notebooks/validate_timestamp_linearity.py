
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = "data/paderborn/raw"
OUTPUT = "data/paderborn/processed/timestamp_linearity_audit.csv"

files = glob.glob(
    os.path.join(ROOT, "**", "*.mat"),
    recursive=True
)

results = []

print("TIMESTAMP LINEARITY VALIDATION")
print("=" * 65)

for count, file_path in enumerate(files, start=1):
    try:
        data = sio.loadmat(file_path, simplify_cells=True)
        main_key = next(k for k in data if not k.startswith("__"))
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

        n = len(t)
        indices = np.arange(n, dtype=np.float64)

        # Fit a straight line to time versus sample index
        slope, intercept = np.polyfit(indices, t, 1)

        fitted_time = intercept + slope * indices
        residual = t - fitted_time

        residual_us = residual * 1e6

        results.append({
            "file": os.path.basename(file_path),
            "path": file_path,
            "samples": n,
            "fitted_fs": 1 / slope,
            "duration_fs": (n - 1) / (t[-1] - t[0]),
            "residual_rms_us": np.sqrt(np.mean(residual_us**2)),
            "residual_max_abs_us": np.max(np.abs(residual_us)),
            "residual_p99_abs_us": np.percentile(
                np.abs(residual_us), 99
            ),
            "residual_p999_abs_us": np.percentile(
                np.abs(residual_us), 99.9
            ),
            "status": "OK"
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

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
df.to_csv(OUTPUT, index=False)

valid = df[df["status"] == "OK"]

print("\nSUMMARY")
print("=" * 65)
print("Successful:", len(valid))
print("Errors:", (df["status"] == "ERROR").sum())

print("\nFITTED SAMPLING RATE:")
print(valid["fitted_fs"].describe())

print("\nTIMESTAMP RESIDUALS (microseconds):")
print(
    valid[
        [
            "residual_rms_us",
            "residual_max_abs_us",
            "residual_p99_abs_us",
            "residual_p999_abs_us"
        ]
    ].describe()
)

print("\n20 RECORDINGS WITH LARGEST MAXIMUM RESIDUAL:")
print(
    valid.sort_values(
        "residual_max_abs_us",
        ascending=False
    )[
        [
            "file",
            "fitted_fs",
            "residual_rms_us",
            "residual_max_abs_us",
            "residual_p999_abs_us"
        ]
    ].head(20).to_string(index=False)
)

print("\nSaved:", OUTPUT)
print("TIMESTAMP LINEARITY VALIDATION COMPLETED")
