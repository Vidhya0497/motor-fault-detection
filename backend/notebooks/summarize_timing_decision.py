
import pandas as pd
import numpy as np

path = "data/paderborn/processed/final_timing_quality_audit.csv"
df = pd.read_csv(path)

valid = df[df["status"] != "ERROR"].copy()

# Difference between measured average rate and nominal 64 kHz
valid["rate_deviation_percent"] = (
    (valid["fs_from_duration"] - 64000).abs() / 64000
) * 100

print("TIMING DECISION SUMMARY")
print("=" * 65)

print("\n1. RECORDING COUNTS")
print("Total:", len(valid))
print("Within 0.5% of 64 kHz:",
      (valid["rate_deviation_percent"] <= 0.5).sum())
print("Within 1% of 64 kHz:",
      (valid["rate_deviation_percent"] <= 1).sum())
print("More than 1% from 64 kHz:",
      (valid["rate_deviation_percent"] > 1).sum())

print("\n2. LONGEST IRREGULAR RUN")
print("No irregular intervals:",
      (valid["longest_bad_run"] == 0).sum())
print("1 to 10 intervals:",
      valid["longest_bad_run"].between(1, 10).sum())
print("11 to 100 intervals:",
      valid["longest_bad_run"].between(11, 100).sum())
print("101 to 1000 intervals:",
      valid["longest_bad_run"].between(101, 1000).sum())
print("More than 1000 intervals:",
      (valid["longest_bad_run"] > 1000).sum())

print("\n3. RECORDINGS WITH RATE DEVIATION ABOVE 0.5%")
print(
    valid[valid["rate_deviation_percent"] > 0.5][
        ["file", "samples", "fs_from_duration",
         "rate_deviation_percent", "longest_bad_run"]
    ].to_string(index=False)
)

print("\n4. RECORDINGS WITH LONG IRREGULAR RUNS")
print(
    valid[valid["longest_bad_run"] > 1000][
        ["file", "samples", "fs_from_duration",
         "bad_fraction", "longest_bad_run",
         "run_duration_seconds"]
    ].to_string(index=False)
)

print("\nSUMMARY COMPLETED")
