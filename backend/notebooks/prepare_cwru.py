
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio

PROJECT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT / "data/cwru"
OUTPUT_DIR = PROJECT / "data/cwru/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 12000

# First experiment: healthy vs faulty.
SELECTED_FILES = {
    "normal": [97, 98, 99, 100],
    "inner_race": [105, 106, 107, 108, 169, 170, 171, 172],
    "outer_race": [130, 131, 132, 133, 197, 198, 199, 200],
}

LABELS = {
    "normal": 0,
    "inner_race": 1,
    "outer_race": 1,
}

manifest_rows = []
errors = []

print("CWRU SIGNAL PREPARATION")
print("=" * 60)

for condition, file_numbers in SELECTED_FILES.items():

    for number in file_numbers:

        filename = f"{number}.mat"
        file_path = RAW_DIR / condition / filename

        try:
            if not file_path.exists():
                raise FileNotFoundError(str(file_path))

            mat = sio.loadmat(file_path)

            expected_key = f"X{number:03d}_DE_time"

            if expected_key not in mat:
                raise KeyError(
                    f"Expected signal key not found: {expected_key}"
                )

            signal = np.asarray(
                mat[expected_key],
                dtype=np.float64
            ).flatten()

            if len(signal) == 0:
                raise ValueError("Empty vibration signal")

            if not np.all(np.isfinite(signal)):
                raise ValueError("NaN or infinite values detected")

            # CWRU selected recordings are already at 12 kHz.
            output_path = OUTPUT_DIR / (
                f"{condition}_{number}.npy"
            )

            np.save(output_path, signal)

            manifest_rows.append({
                "recording_id": f"{condition}_{number}",
                "file": filename,
                "condition": condition,
                "label": LABELS[condition],
                "domain": "cwru",
                "sampling_rate": FS,
                "n_samples": len(signal),
                "duration_s": len(signal) / FS,
                "minimum": np.min(signal),
                "maximum": np.max(signal),
                "standard_deviation": np.std(signal),
                "output_file": str(
                    output_path.relative_to(PROJECT)
                ),
            })

            print(
                f"PASS: {condition}/{filename} "
                f"({len(signal)} samples)"
            )

        except Exception as error:

            errors.append({
                "file": filename,
                "condition": condition,
                "error": str(error),
            })

manifest = pd.DataFrame(manifest_rows)

manifest_path = OUTPUT_DIR / "cwru_manifest.csv"
manifest.to_csv(manifest_path, index=False)

error_path = OUTPUT_DIR / "cwru_errors.csv"
pd.DataFrame(errors).to_csv(error_path, index=False)

print("\nCWRU PREPARATION SUMMARY")
print("=" * 60)

print("Expected recordings:", 20)
print("Successful recordings:", len(manifest))
print("Errors:", len(errors))

if not manifest.empty:
    print("\nRECORDINGS BY CONDITION")
    print(manifest.groupby("condition")["recording_id"].count())

print("\nSaved manifest:", manifest_path)
print("Saved error report:", error_path)

print("\nCWRU PREPARATION COMPLETED")
