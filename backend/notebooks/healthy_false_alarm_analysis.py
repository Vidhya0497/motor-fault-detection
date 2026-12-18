
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = ROOT / "results" / "cnn_feature_vectors.csv"
OUTPUT_DIR = ROOT / "results"

df = pd.read_csv(FEATURE_PATH)

feature_cols = [
    c for c in df.columns if c.startswith("feature_")
]

# Healthy adaptation data
adapt = df[
    df["group"] == "Paderborn healthy adaptation"
]

# Separate healthy test recordings
healthy_test = df[
    df["group"] == "Paderborn healthy test"
]

# Fit healthy reference
model = LedoitWolf().fit(
    adapt[feature_cols].to_numpy()
)

adapt_scores = model.mahalanobis(
    adapt[feature_cols].to_numpy()
)

threshold = np.percentile(adapt_scores, 99)

# Score healthy test windows
healthy_test = healthy_test.copy()

healthy_test["distance_score"] = model.mahalanobis(
    healthy_test[feature_cols].to_numpy()
)

healthy_test["false_alarm"] = (
    healthy_test["distance_score"] > threshold
)

print("\nHEALTHY FALSE-ALARM ANALYSIS")
print("=" * 65)

print("Threshold:", round(threshold, 6))

print(
    "Window false alarm rate:",
    f"{healthy_test['false_alarm'].mean():.2%}"
)

# Recording-level analysis
recording_results = []

for recording_id, group in healthy_test.groupby("recording_id"):

    alarm_count = int(group["false_alarm"].sum())

    total_windows = len(group)

    alarm_fraction = alarm_count / total_windows

    recording_results.append({
        "recording_id": recording_id,
        "windows": total_windows,
        "false_alarm_windows": alarm_count,
        "false_alarm_fraction": alarm_fraction,
        "recording_flagged": alarm_fraction > 0.5
    })

recording_df = pd.DataFrame(recording_results)

print("\nRECORDING-LEVEL FALSE ALARMS")
print("=" * 65)

print(
    "Healthy recordings:",
    len(recording_df)
)

print(
    "Recordings with more than 50% alarm windows:",
    recording_df["recording_flagged"].sum()
)

print(
    "Recording-level false alarm rate:",
    f"{recording_df['recording_flagged'].mean():.2%}"
)

print("\nINDIVIDUAL RECORDING RESULTS")

print(
    recording_df.sort_values(
        "false_alarm_fraction",
        ascending=False
    ).to_string(index=False)
)

recording_df.to_csv(
    OUTPUT_DIR / "healthy_recording_false_alarms.csv",
    index=False
)

print("\nSaved:")
print("results/healthy_recording_false_alarms.csv")
