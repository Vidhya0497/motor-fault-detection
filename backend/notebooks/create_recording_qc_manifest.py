
import os
import pandas as pd

input_path = (
    "data/paderborn/processed/"
    "final_timing_quality_audit.csv"
)

output_path = (
    "data/paderborn/processed/"
    "recording_qc_manifest.csv"
)

df = pd.read_csv(input_path)

df = df[df["status"] != "ERROR"].copy()

df["rate_deviation_percent"] = (
    (df["fs_from_duration"] - 64000).abs()
    / 64000
) * 100

def decide(row):

    # Severe timing anomalies: do not use in first experiment
    if (
        row["rate_deviation_percent"] > 5
        or row["longest_bad_run"] > 10000
    ):
        return "EXCLUDE_CANDIDATE"

    # Moderate anomalies: retain only after further validation
    if (
        row["rate_deviation_percent"] > 1
        or row["longest_bad_run"] > 1000
    ):
        return "REVIEW"

    return "CANDIDATE"

df["qc_decision"] = df.apply(decide, axis=1)

os.makedirs(
    os.path.dirname(output_path),
    exist_ok=True
)

df.to_csv(output_path, index=False)

print("RECORDING QC MANIFEST")
print("=" * 60)

print("\nDECISION COUNTS:")
print(df["qc_decision"].value_counts())

print("\nEXCLUDE CANDIDATES:")
print(
    df[df["qc_decision"] == "EXCLUDE_CANDIDATE"][
        ["file", "samples", "rate_deviation_percent",
         "longest_bad_run"]
    ].to_string(index=False)
)

print("\nREVIEW RECORDINGS:")
print(
    df[df["qc_decision"] == "REVIEW"][
        ["file", "rate_deviation_percent",
         "longest_bad_run"]
    ].to_string(index=False)
)

print("\nSaved:", output_path)
print("QC MANIFEST CREATED")
