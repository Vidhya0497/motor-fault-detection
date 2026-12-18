
import pandas as pd
from pathlib import Path

project = Path(__file__).resolve().parents[1]

qc_path = (
    project / "data/paderborn/processed/recording_qc_manifest.csv"
)

manifest_path = (
    project / "data/paderborn/processed/resampled_12k/"
    "paderborn_resampled_manifest.csv"
)

qc = pd.read_csv(qc_path)
manifest = pd.read_csv(manifest_path)

# Use the correct provisional decision column.
lookup = dict(
    zip(qc["file"].astype(str), qc["qc_decision"].astype(str))
)

manifest["qc_decision"] = (
    manifest["file"].astype(str).map(lookup)
)

if manifest["qc_decision"].isna().any():
    missing = manifest.loc[
        manifest["qc_decision"].isna(), "file"
    ].tolist()
    raise ValueError(f"Missing QC decisions: {missing}")

print("CORRECTED QC DECISION COUNTS")
print("=" * 50)
print(manifest["qc_decision"].value_counts())

print("\nCONDITION BY QC DECISION")
print(pd.crosstab(
    manifest["condition"],
    manifest["qc_decision"]
))

# Save as a separate file; preserve the original manifest.
output_path = manifest_path.parent / (
    "paderborn_resampled_manifest_corrected.csv"
)

manifest.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("QC manifest correction completed.")
