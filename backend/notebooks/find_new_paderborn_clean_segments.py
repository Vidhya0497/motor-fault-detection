
import scipy.io
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "paderborn" / "raw"
QC_PATH = ROOT / "data" / "paderborn" / "processed" / "new_paderborn_timing_qc.csv"

OUTPUT = ROOT / "data" / "paderborn" / "processed"

GROUPS = ["K002", "K003", "KA03", "KI03"]

NOMINAL_FS = 64000
NOMINAL_DT = 1.0 / NOMINAL_FS
DEVIATION_LIMIT = 0.05
MIN_DURATION = 2.0

qc = pd.read_csv(QC_PATH)

segments = []
recording_summary = []

print("\nNEW PADERBORN CLEAN SEGMENT ANALYSIS")
print("=" * 70)

for condition in GROUPS:

    group_qc = qc[qc["condition"] == condition]

    print(f"\nProcessing {condition}: {len(group_qc)} recordings")

    for _, row in group_qc.iterrows():

        file_path = Path(row["path"])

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
                        item["Data"],
                        dtype=np.float64
                    ).flatten()

                    x_index = int(item["XIndex"])
                    break

            if vibration is None:
                raise ValueError("vibration_1 not found")

            time_item = x_data[x_index - 1]

            if isinstance(time_item, dict):
                t = np.asarray(
                    time_item["Data"],
                    dtype=np.float64
                ).flatten()
            else:
                t = np.asarray(
                    time_item,
                    dtype=np.float64
                ).flatten()

            if len(t) != len(vibration):
                raise ValueError("Time/signal length mismatch")

            dt = np.diff(t)

            if not np.all(np.isfinite(dt)):
                raise ValueError("Invalid time intervals")

            if not np.all(dt > 0):
                raise ValueError("Non-increasing timestamps")

            bad = (
                np.abs(dt - NOMINAL_DT)
                / NOMINAL_DT
            ) > DEVIATION_LIMIT

            # A bad interval breaks continuity.
            # Each remaining run is a clean segment.
            good_interval = ~bad

            boundaries = np.where(
                np.diff(
                    np.r_[False, good_interval, False].astype(int)
                ) != 0
            )[0]

            valid_segments = []

            for start, end in zip(
                boundaries[::2],
                boundaries[1::2]
            ):

                start_sample = int(start)
                end_sample = int(end + 1)

                if end_sample - start_sample < 2:
                    continue

                duration = (
                    t[end_sample - 1] - t[start_sample]
                )

                valid_segments.append({
                    "start_sample": start_sample,
                    "end_sample": end_sample,
                    "start_time_s": float(t[start_sample]),
                    "end_time_s": float(t[end_sample - 1]),
                    "duration_s": float(duration)
                })

            if valid_segments:

                longest = max(
                    valid_segments,
                    key=lambda x: x["duration_s"]
                )

                for segment in valid_segments:

                    segments.append({
                        "condition": condition,
                        "file": file_path.name,
                        "recording_id": file_path.stem,
                        **segment
                    })

                recording_summary.append({
                    "condition": condition,
                    "file": file_path.name,
                    "recording_id": file_path.stem,
                    "number_of_clean_segments": len(valid_segments),
                    "longest_clean_duration_s": longest["duration_s"],
                    "longest_start_sample": longest["start_sample"],
                    "longest_end_sample": longest["end_sample"],
                    "longest_start_time_s": longest["start_time_s"],
                    "longest_end_time_s": longest["end_time_s"]
                })

            else:

                recording_summary.append({
                    "condition": condition,
                    "file": file_path.name,
                    "recording_id": file_path.stem,
                    "number_of_clean_segments": 0,
                    "longest_clean_duration_s": 0,
                    "longest_start_sample": 0,
                    "longest_end_sample": 0,
                    "longest_start_time_s": 0,
                    "longest_end_time_s": 0
                })

        except Exception as exc:

            print("ERROR:", file_path.name, exc)

segment_df = pd.DataFrame(segments)
summary_df = pd.DataFrame(recording_summary)

segment_df.to_csv(
    OUTPUT / "new_paderborn_clean_segments.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT / "new_paderborn_recording_summary.csv",
    index=False
)

print("\nRECORDING-LEVEL CLEAN SEGMENT SUMMARY")
print("=" * 70)

for condition in GROUPS:

    group = summary_df[
        summary_df["condition"] == condition
    ]

    eligible = (
        group["longest_clean_duration_s"] >= MIN_DURATION
    )

    print(f"\n{condition}")
    print("Total recordings:", len(group))
    print("At least 2 seconds:", int(eligible.sum()))
    print(
        "Longest clean duration:",
        round(group["longest_clean_duration_s"].max(), 4)
    )

print("\nTOTAL")
print("Recordings:", len(summary_df))
print(
    "Eligible at 2 seconds:",
    int(
        (
            summary_df["longest_clean_duration_s"]
            >= MIN_DURATION
        ).sum()
    )
)

print("\nSaved:")
print("new_paderborn_clean_segments.csv")
print("new_paderborn_recording_summary.csv")

print("\nCLEAN SEGMENT ANALYSIS COMPLETED")
