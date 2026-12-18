
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

FILE = (
    PROJECT
    / "results/unseen_healthy_reference_window_results.csv"
)

df = pd.read_csv(FILE)

healthy = df.loc[df["label"] == 0, "anomaly_score"].to_numpy()
faulty = df.loc[df["label"] == 1, "anomaly_score"].to_numpy()

print("\nANOMALY SCORE DISTRIBUTION")
print("=" * 65)

for name, scores in [
    ("HEALTHY", healthy),
    ("FAULTY", faulty)
]:
    print(f"\n{name}")
    print("Count:", len(scores))
    print("Minimum:", round(float(np.min(scores)), 4))
    print("5th percentile:", round(float(np.percentile(scores, 5)), 4))
    print("25th percentile:", round(float(np.percentile(scores, 25)), 4))
    print("Median:", round(float(np.median(scores)), 4))
    print("75th percentile:", round(float(np.percentile(scores, 75)), 4))
    print("95th percentile:", round(float(np.percentile(scores, 95)), 4))
    print("99th percentile:", round(float(np.percentile(scores, 99)), 4))
    print("Maximum:", round(float(np.max(scores)), 4))

max_healthy = float(np.max(healthy))
min_faulty = float(np.min(faulty))

print("\nSEPARATION CHECK")
print("=" * 65)

print("Maximum healthy score:", round(max_healthy, 4))
print("Minimum faulty score:", round(min_faulty, 4))

if max_healthy < min_faulty:
    diagnostic_threshold = (max_healthy + min_faulty) / 2

    print("Result: Complete score separation in this test.")
    print(
        "Diagnostic separating threshold:",
        round(diagnostic_threshold, 4)
    )
else:
    print("Result: Healthy and faulty score ranges overlap.")
    print("No single threshold perfectly separates these test windows.")

print("\nGROUP-WISE SCORE DISTRIBUTION")
print("=" * 65)

for group, frame in df.groupby("condition"):

    scores = frame["anomaly_score"].to_numpy()

    print(
        f"\n{group}",
        "| Count:", len(scores),
        "| Minimum:", round(float(np.min(scores)), 4),
        "| Median:", round(float(np.median(scores)), 4),
        "| Maximum:", round(float(np.max(scores)), 4)
    )

print("\nANALYSIS COMPLETED")
