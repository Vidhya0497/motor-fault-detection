
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "paderborn" / "processed"
OUTPUT_DIR = DATA_DIR / "new_paderborn_resampled_12k"

MANIFEST_FILE = OUTPUT_DIR / "new_paderborn_resampled_manifest.csv"

FS = 12000

manifest = pd.read_csv(MANIFEST_FILE)

results = []
errors = []

print("\nNEW PADERBORN RESAMPLED SIGNAL VALIDATION")
print("=" * 70)

for row in manifest.itertuples(index=False):

    try:
        file_path = Path(row.output_file)

        if not file_path.exists():
            raise FileNotFoundError(str(file_path))

        signal = np.load(file_path)

        if signal.ndim != 1:
            raise ValueError(f"Expected 1D signal, got shape {signal.shape}")

        if len(signal) == 0:
            raise ValueError("Empty signal")

        if not np.all(np.isfinite(signal)):
            raise ValueError("NaN or infinite values found")

        duration = len(signal) / FS

        manifest_duration = float(row.duration_s)

        if abs(duration - manifest_duration) > 1 / FS:
            raise ValueError("Duration does not match manifest")

        results.append({
            "condition": row.condition,
            "recording_id": row.recording_id,
            "samples": len(signal),
            "sampling_rate": FS,
            "duration_s": duration,
            "minimum": float(signal.min()),
            "maximum": float(signal.max()),
            "standard_deviation": float(signal.std()),
            "status": "PASS",
        })

    except Exception as exc:
        errors.append({
            "recording_id": row.recording_id,
            "error": str(exc),
        })

    if len(results) + len(errors) % 25 == 0:
        pass

validation = pd.DataFrame(results)
error_df = pd.DataFrame(errors)

validation.to_csv(
    OUTPUT_DIR / "new_paderborn_signal_validation.csv",
    index=False
)

error_df.to_csv(
    OUTPUT_DIR / "new_paderborn_validation_errors.csv",
    index=False
)

print("\nVALIDATION SUMMARY")
print("=" * 70)

print("Manifest recordings:", len(manifest))
print("Passed:", len(validation))
print("Errors:", len(error_df))

if not validation.empty:
    print("\nResults by group:")
    print(
        validation.groupby("condition")
        .agg(
            recordings=("recording_id", "count"),
            min_duration=("duration_s", "min"),
            mean_duration=("duration_s", "mean"),
            max_duration=("duration_s", "max"),
        )
        .round(3)
    )

print("\nValidation report saved.")
print("VALIDATION COMPLETED")
