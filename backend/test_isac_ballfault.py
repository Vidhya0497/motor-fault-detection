import sys
from pathlib import Path

import pandas as pd
import numpy as np

from src.prediction import predict_vibration

ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = Path(
    r"D:\MotorFaultProject\ExternalDatasets\ISAC\RMF_Dataset\\Ball Fault\\Acquisition_ballfault_1_10hz.csv"
)

BUNDLE_PATH = ROOT / "backend" / "data" / "models" / "paderborn_deployment_bundle.pth"

print("Loading ISAC healthy recording...")
df = pd.read_csv(CSV_PATH, skiprows=24)

print("Loaded shape:", df.shape)
print("Using frozen Paderborn deployment bundle:", BUNDLE_PATH)

results = []

for channel in [f"AI Channel {i}" for i in range(12)]:
    print(f"\nTesting {channel}...")

    signal = df[channel].to_numpy(dtype=np.float64)

    result = predict_vibration(
        signal=signal,
        original_sampling_rate=10000,
        bundle_path=BUNDLE_PATH,
    )

    results.append({
        "channel": channel,
        "status": result["status"],
        "mean_score": result["mean_anomaly_score"],
        "median_score": result["median_anomaly_score"],
        "faulty_window_fraction": result["faulty_window_fraction"],
        "windows": result["number_of_windows"],
        "threshold": result["threshold"],
    })

    print(
        f'{result["status"]} | '
        f'Mean score: {result["mean_anomaly_score"]:.2f} | '
        f'Faulty windows: {result["faulty_window_fraction"]:.2%}'
    )

output = pd.DataFrame(results)

print("\n========== ISAC HEALTHY RECORDING RESULTS ==========")
print(output.to_string(index=False))

output.to_csv("isac_ballfault_channel_test.csv", index=False)
print("\nSaved: isac_ballfault_channel_test.csv")
