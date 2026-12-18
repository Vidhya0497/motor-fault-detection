
import scipy.io
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "paderborn" / "raw"
OUTPUT = ROOT / "data" / "paderborn" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["K002", "K003", "KA03", "KI03"]

NOMINAL_FS = 64000
NOMINAL_DT = 1.0 / NOMINAL_FS

rows = []
errors = []

print("\nNEW PADERBORN TIMING QUALITY CHECK")
print("=" * 70)

for condition in GROUPS:

    files = sorted((RAW / condition).rglob("*.mat"))

    print(f"\nChecking {condition}: {len(files)} files")

    for file_path in files:

        try:
            data = scipy.io.loadmat(
                file_path,
                simplify_cells=True
            )

            main_keys = [
                k for k in data if not k.startswith("__")
            ]

            main = data[main_keys[0]]

            y_data = main["Y"]
            x_data = main["X"]

            if not isinstance(y_data, list):
                y_data = [y_data]

            if not isinstance(x_data, list):
                x_data = [x_data]

            vibration = None
            x_index = None

            for item in y_data:
                if (
                    isinstance(item, dict)
                    and item.get("Name") == "vibration_1"
                ):
                    vibration = np.asarray(
                        item["Data"], dtype=np.float64
                    ).flatten()

                    x_index = int(item["XIndex"])
                    break

            if vibration is None:
                raise ValueError("vibration_1 not found")

            time_index = x_index - 1
            time_item = x_data[time_index]

            if isinstance(time_item, dict):
                t = np.asarray(
                    time_item["Data"], dtype=np.float64
                ).flatten()
            else:
                t = np.asarray(
                    time_item, dtype=np.float64
                ).flatten()

            if len(t) != len(vibration):
                raise ValueError(
                    "Vibration/time length mismatch"
                )

            if len(t) < 2:
                raise ValueError("Insufficient samples")

            if (
                not np.all(np.isfinite(t))
                or not np.all(np.isfinite(vibration))
            ):
                raise ValueError("NaN or infinite values")

            dt = np.diff(t)

            if not np.all(dt > 0):
                raise ValueError("Non-increasing time axis")

            deviation = np.abs(
                dt - NOMINAL_DT
            ) / NOMINAL_DT

            bad = deviation > 0.05

            # Longest consecutive run of bad intervals
            longest_run = 0
            current_run = 0

            for value in bad:
                if value:
                    current_run += 1
                    longest_run = max(
                        longest_run, current_run
                    )
                else:
                    current_run = 0

            duration = t[-1] - t[0]
            fs_duration = (len(t) - 1) / duration

            rows.append({
                "condition": condition,
                "file": file_path.name,
                "path": str(file_path),
                "samples": len(vibration),
                "duration_seconds": duration,
                "fs_from_duration": fs_duration,
                "bad_interval_count": int(bad.sum()),
                "bad_fraction": float(bad.mean()),
                "longest_bad_run": longest_run,
                "minimum_interval": float(dt.min()),
                "maximum_interval": float(dt.max()),
                "status": "PASS"
            })

        except Exception as exc:

            errors.append({
                "condition": condition,
                "file": file_path.name,
                "error": str(exc)
            })

    print(f"Completed {condition}")

manifest = pd.DataFrame(rows)

if not manifest.empty:

    manifest["rate_deviation_percent"] = (
        abs(
            manifest["fs_from_duration"] - NOMINAL_FS
        ) / NOMINAL_FS * 100
    )

    manifest.to_csv(
        OUTPUT / "new_paderborn_timing_qc.csv",
        index=False
    )

    print("\nTIMING SUMMARY")
    print("=" * 70)

    print("Successful:", len(manifest))
    print("Errors:", len(errors))

    print("\nBy bearing group:")

    print(
        manifest.groupby("condition").agg(
            recordings=("file", "count"),
            median_fs=("fs_from_duration", "median"),
            max_rate_deviation=(
                "rate_deviation_percent", "max"
            ),
            median_bad_fraction=("bad_fraction", "median"),
            max_bad_fraction=("bad_fraction", "max"),
            max_bad_run=("longest_bad_run", "max")
        ).round(5).to_string()
    )

    print("\nFiles with largest irregular interval fractions:")

    print(
        manifest.sort_values(
            "bad_fraction", ascending=False
        ).head(15)[
            [
                "condition",
                "file",
                "fs_from_duration",
                "bad_fraction",
                "longest_bad_run"
            ]
        ].to_string(index=False)
    )

if errors:

    pd.DataFrame(errors).to_csv(
        OUTPUT / "new_paderborn_timing_errors.csv",
        index=False
    )

print("\nSaved: data/paderborn/processed/new_paderborn_timing_qc.csv")
print("\nTIMING QC COMPLETED")
