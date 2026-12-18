
from pathlib import Path
import numpy as np
import pandas as pd

from predict_vibration import (
    load_detector,
    predict_vibration
)

PROJECT = Path(__file__).resolve().parents[1]

MANIFEST = (
    PROJECT / "data" / "paderborn" / "processed"
    / "new_paderborn_resampled_12k"
    / "new_paderborn_resampled_manifest.csv"
)

OUTPUT = PROJECT / "results" / "prediction_function_test.csv"

manifest = pd.read_csv(MANIFEST)

# Select one recording from each category.
recordings = [
    ("K003", "N09_M07_F10_K003_1", "Healthy"),
    ("KA03", "N09_M07_F10_KA03_1", "Outer race fault"),
    ("KI03", "N09_M07_F10_KI03_1", "Inner race fault"),
]

detector = load_detector()

results = []

for condition, recording_id, description in recordings:

    row = manifest[
        manifest["recording_id"] == recording_id
    ]

    if len(row) != 1:
        raise ValueError(
            f"Recording not found uniquely: {recording_id}"
        )

    file_path = Path(row.iloc[0]["output_file"])
    sampling_rate = int(row.iloc[0]["sampling_rate"])

    print("\n" + "=" * 65)
    print("Testing:", description)
    print("Recording:", recording_id)

    signal = np.load(file_path)

    result = predict_vibration(
        signal,
        sampling_rate,
        detector
    )

    print("\nPREDICTION")
    print("Expected category:", description)
    print("Predicted status:", result["status"])
    print("Mean score:", result["mean_anomaly_score"])
    print("Median score:", result["median_anomaly_score"])
    print("Threshold:", result["threshold"])
    print("Faulty window fraction:", result["faulty_window_fraction"])

    results.append({
        "recording_id": recording_id,
        "condition": condition,
        "expected_category": description,
        "predicted_status": result["status"],
        "threshold": result["threshold"],
        "windows": result["number_of_windows"],
        "mean_score": result["mean_anomaly_score"],
        "median_score": result["median_anomaly_score"],
        "faulty_window_fraction": result["faulty_window_fraction"]
    })

output = pd.DataFrame(results)
output.to_csv(OUTPUT, index=False)

print("\n" + "=" * 65)
print("PREDICTION FUNCTION TEST SUMMARY")
print(output.to_string(index=False))

print("\nSaved:", OUTPUT)
print("\nPREDICTION FUNCTION TEST COMPLETED")
