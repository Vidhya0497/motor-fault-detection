
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio

# Make the project root importable when this script runs from notebooks/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.resample import to_12k

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

SEGMENT_CSV = PROJECT_ROOT / "data/paderborn/processed/recording_level_segment_summary.csv"
QC_CSV = PROJECT_ROOT / "data/paderborn/processed/recording_qc_manifest.csv"
RAW_DIR = PROJECT_ROOT / "data/paderborn/raw"
OUTPUT_DIR = PROJECT_ROOT / "data/paderborn/processed/resampled_12k"

MIN_DURATION = 2.0
TARGET_FS = 12000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# These two recordings were identified as severe timing outliers.
EXCLUDED_FILES = {
    "N15_M07_F04_KA01_16.mat",
    "N15_M07_F10_KA01_15.mat",
}

LABELS = {
    "K001": 0,  # healthy
    "KA01": 1,  # faulty: outer race
    "KI01": 1,  # faulty: inner race
}

# --------------------------------------------------
# LOAD RECORDING-LEVEL SEGMENTS
# --------------------------------------------------

segments = pd.read_csv(SEGMENT_CSV)

required = {
    "file",
    "condition",
    "duration_s",
    "start_time_s",
    "end_time_s",
}

missing = required - set(segments.columns)

if missing:
    raise ValueError(
        f"Missing columns in recording-level CSV: {missing}"
    )

# Keep the longest segment per original recording.
best_segments = (
    segments.sort_values("duration_s", ascending=False)
    .drop_duplicates(subset=["file", "condition"])
    .copy()
)

# Keep segments with at least two seconds.
best_segments = best_segments[
    best_segments["duration_s"] >= MIN_DURATION
].copy()

# Exclude the two severe timing outliers.
best_segments = best_segments[
    ~best_segments["file"].isin(EXCLUDED_FILES)
].copy()

# --------------------------------------------------
# LOAD TIMING REVIEW STATUS, IF AVAILABLE
# --------------------------------------------------

qc_lookup = {}

if QC_CSV.exists():
    qc = pd.read_csv(QC_CSV)

    # Find the column containing CANDIDATE / REVIEW /
    # EXCLUDE_CANDIDATE values.
    status_column = None

    for column in qc.columns:
        values = set(
            qc[column].dropna().astype(str).str.upper()
        )

        if values.intersection({
            "CANDIDATE",
            "REVIEW",
            "EXCLUDE_CANDIDATE",
        }):
            status_column = column
            break

    if "file" in qc.columns and status_column:
        qc_lookup = dict(
            zip(
                qc["file"].astype(str),
                qc[status_column].astype(str).str.upper()
            )
        )

# --------------------------------------------------
# PROCESS RECORDINGS
# --------------------------------------------------

manifest_rows = []
errors = []

print("PADERBORN BATCH RESAMPLING")
print("=" * 65)
print("Eligible recordings after duration and severe-outlier filters:",
      len(best_segments))

for index, row in best_segments.reset_index(drop=True).iterrows():

    filename = str(row["file"])
    condition = str(row["condition"])

    try:
        # Locate original MATLAB file.
        file_path = RAW_DIR / condition / condition / filename

        if not file_path.exists():
            raise FileNotFoundError(str(file_path))

        # Load MATLAB data.
        mat = sio.loadmat(
            file_path,
            simplify_cells=True
        )

        main_key = next(
            key for key in mat
            if not key.startswith("__")
        )

        main = mat[main_key]

        # Find vibration_1 by its channel name.
        vibration_channel = next(
            channel for channel in main["Y"]
            if channel["Name"] == "vibration_1"
        )

        signal = np.asarray(
            vibration_channel["Data"],
            dtype=np.float64
        ).flatten()

        # Find the time axis linked to vibration_1.
        x_index = int(vibration_channel["XIndex"])

        timestamps = np.asarray(
            main["X"][x_index - 1]["Data"],
            dtype=np.float64
        ).flatten()

        if len(signal) != len(timestamps):
            raise ValueError("Signal and timestamp lengths differ.")

        # Extract the selected clean segment.
        start_time = float(row["start_time_s"])
        end_time = float(row["end_time_s"])

        mask = (
            (timestamps >= start_time) &
            (timestamps <= end_time)
        )

        clean_time = timestamps[mask]
        clean_signal = signal[mask]

        if len(clean_time) < 2:
            raise ValueError("Selected clean segment is too short.")

        # Convert to uniform 64 kHz and then 12 kHz.
        signal_12k = to_12k(clean_time, clean_signal)

        if not np.all(np.isfinite(signal_12k)):
            raise ValueError("NaN or infinite values after resampling.")

        if len(signal_12k) == 0:
            raise ValueError("Resampled signal is empty.")

        # Create a unique filename for the processed recording.
        recording_id = Path(filename).stem
        output_name = f"{condition}__{recording_id}.npy"
        output_path = OUTPUT_DIR / output_name

        np.save(output_path, signal_12k)

        qc_status = qc_lookup.get(filename, "NOT_FOUND")

        manifest_rows.append({
            "recording_id": recording_id,
            "file": filename,
            "condition": condition,
            "label": LABELS[condition],
            "domain": "paderborn",
            "sampling_rate": TARGET_FS,
            "n_samples": len(signal_12k),
            "duration_s": len(signal_12k) / TARGET_FS,
            "clean_start_time_s": start_time,
            "clean_end_time_s": end_time,
            "qc_status": qc_status,
            "output_file": str(output_path.relative_to(PROJECT_ROOT)),
        })

    except Exception as error:
        errors.append({
            "file": filename,
            "condition": condition,
            "error": str(error),
        })

    completed = index + 1

    if completed % 20 == 0 or completed == len(best_segments):
        print(f"Processed {completed}/{len(best_segments)}")

# --------------------------------------------------
# SAVE MANIFEST AND ERROR REPORT
# --------------------------------------------------

manifest = pd.DataFrame(manifest_rows)

manifest_path = OUTPUT_DIR / "paderborn_resampled_manifest.csv"
manifest.to_csv(manifest_path, index=False)

error_path = OUTPUT_DIR / "paderborn_resampling_errors.csv"
pd.DataFrame(errors).to_csv(error_path, index=False)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\nRESAMPLING SUMMARY")
print("=" * 65)

print("Selected recordings:", len(best_segments))
print("Successfully processed:", len(manifest))
print("Errors:", len(errors))

if not manifest.empty:
    print("\nRECORDINGS BY CONDITION")
    print(manifest.groupby("condition")["recording_id"].nunique())

    print("\nRECORDINGS BY TIMING STATUS")
    print(manifest["qc_status"].value_counts(dropna=False))

    print("\nRESAMPLED SAMPLE COUNTS")
    print(manifest.groupby("condition")["n_samples"].describe().round(1))

print("\nSaved manifest:", manifest_path)
print("Saved error report:", error_path)
print("\nBATCH RESAMPLING COMPLETED")
