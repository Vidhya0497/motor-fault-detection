
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT / "data/paderborn/processed/resampled_12k"

MANIFEST = DATA_DIR / "paderborn_resampled_manifest_corrected.csv"

TARGET_FS = 12000

manifest = pd.read_csv(MANIFEST)

candidates = manifest[
    manifest["qc_decision"] == "CANDIDATE"
].copy()

results = []

print("RESAMPLED PADERBORN QUALITY VALIDATION")
print("=" * 65)
print("Candidate recordings:", len(candidates))

for index, row in candidates.iterrows():

    path = PROJECT / row["output_file"]

    try:
        x = np.load(path).astype(np.float64)

        finite = np.all(np.isfinite(x))
        nonempty = len(x) > 0

        if not finite or not nonempty:
            raise ValueError("Invalid or empty signal")

        # Power spectral density.
        frequencies, power = welch(
            x,
            fs=TARGET_FS,
            nperseg=min(4096, len(x))
        )

        total_energy = np.sum(power)

        # Frequency bands for diagnostics.
        low_energy = np.sum(
            power[frequencies < 5000]
        )

        near_cutoff_energy = np.sum(
            power[
                (frequencies >= 5800) &
                (frequencies <= 6000)
            ]
        )

        ratio = (
            near_cutoff_energy / low_energy
            if low_energy > 0 else np.nan
        )

        results.append({
            "file": row["file"],
            "condition": row["condition"],
            "n_samples": len(x),
            "duration_s": len(x) / TARGET_FS,
            "minimum": np.min(x),
            "maximum": np.max(x),
            "standard_deviation": np.std(x),
            "finite": finite,
            "energy_below_5k": low_energy,
            "energy_5_8k_to_6k": near_cutoff_energy,
            "near_cutoff_to_low_ratio": ratio,
            "validation": "PASS"
        })

    except Exception as error:

        results.append({
            "file": row["file"],
            "condition": row["condition"],
            "validation": "ERROR",
            "error": str(error)
        })

    if len(results) % 20 == 0 or len(results) == len(candidates):
        print(f"Checked {len(results)}/{len(candidates)}")

report = pd.DataFrame(results)

report_path = DATA_DIR / "paderborn_signal_validation.csv"

report.to_csv(report_path, index=False)

print("\nVALIDATION SUMMARY")
print("=" * 65)

print(report["validation"].value_counts())

successful = report[
    report["validation"] == "PASS"
]

if not successful.empty:

    print("\nRECORDINGS BY CONDITION")
    print(successful.groupby("condition")["file"].count())

    print("\nSIGNAL DURATION")
    print(successful.groupby("condition")["duration_s"].describe().round(3))

    print("\nNEAR-CUTOFF ENERGY RATIO")
    print(successful.groupby("condition")[
        "near_cutoff_to_low_ratio"
    ].describe().round(6))

print("\nSaved:", report_path)
print("VALIDATION COMPLETED")
