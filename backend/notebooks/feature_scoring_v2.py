
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = ROOT / "results" / "cnn_feature_vectors.csv"

OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(FEATURE_PATH)

feature_cols = [
    c for c in df.columns if c.startswith("feature_")
]

print("\nHEALTHY-REFERENCE FEATURE SCORING")
print("=" * 65)

print("Total feature vectors:", len(df))
print("Feature dimensions:", len(feature_cols))

# ============================================================
# 3. SELECT GROUPS
# ============================================================

adapt = df[
    df["group"] == "Paderborn healthy adaptation"
]

healthy_test = df[
    (df["group"] == "Paderborn healthy test")
]

faulty_test = df[
    (df["group"] == "Paderborn faulty test")
]

if min(len(adapt), len(healthy_test), len(faulty_test)) == 0:
    raise ValueError("One or more required groups are empty.")

X_adapt = adapt[feature_cols].to_numpy()
X_healthy = healthy_test[feature_cols].to_numpy()
X_faulty = faulty_test[feature_cols].to_numpy()

print("\nGROUP COUNTS")
print("Healthy adaptation:", len(X_adapt))
print("Healthy test:", len(X_healthy))
print("Faulty test:", len(X_faulty))

# ============================================================
# 4. FIT HEALTHY REFERENCE
# ============================================================

model = LedoitWolf().fit(X_adapt)

scores_adapt = model.mahalanobis(X_adapt)
scores_healthy = model.mahalanobis(X_healthy)
scores_faulty = model.mahalanobis(X_faulty)

# Threshold based only on healthy adaptation data
threshold = np.percentile(scores_adapt, 99)

# ============================================================
# 5. OVERALL PERFORMANCE
# ============================================================

y_true = np.concatenate([
    np.zeros(len(scores_healthy)),
    np.ones(len(scores_faulty))
])

all_scores = np.concatenate([
    scores_healthy,
    scores_faulty
])

auc = roc_auc_score(y_true, all_scores)

false_alarm = np.mean(scores_healthy > threshold)

detection = np.mean(scores_faulty > threshold)

print("\nOVERALL RESULTS")
print("=" * 65)

print(f"AUC: {auc:.4f}")
print(f"Threshold: {threshold:.6f}")
print(f"Healthy test false alarm: {false_alarm:.2%}")
print(f"Fault detection: {detection:.2%}")

# ============================================================
# 6. PERFORMANCE BY FAULT TYPE
# ============================================================

print("\nFAULT-TYPE DETECTION")
print("=" * 65)

fault_results = []

for condition in sorted(faulty_test["condition"].unique()):

    subset = faulty_test[
        faulty_test["condition"] == condition
    ]

    scores = model.mahalanobis(
        subset[feature_cols].to_numpy()
    )

    detection_rate = np.mean(scores > threshold)

    print(
        f"{condition}: "
        f"{detection_rate:.2%} "
        f"({np.sum(scores > threshold)}/{len(scores)})"
    )

    fault_results.append({
        "condition": condition,
        "windows": len(scores),
        "detection_rate": detection_rate
    })

# ============================================================
# 7. RECORDING-LEVEL DETECTION
# ============================================================

print("\nRECORDING-LEVEL RESULTS")
print("=" * 65)

recording_results = []

for recording_id, group in faulty_test.groupby("recording_id"):

    scores = model.mahalanobis(
        group[feature_cols].to_numpy()
    )

    detected = np.mean(scores > threshold)

    recording_results.append({
        "recording_id": recording_id,
        "condition": group["condition"].iloc[0],
        "windows": len(scores),
        "detection_rate": detected,
        "recording_detected": detected > 0.5
    })

recording_df = pd.DataFrame(recording_results)

for condition, group in recording_df.groupby("condition"):

    detected_count = group["recording_detected"].sum()

    print(
        f"{condition}: "
        f"{detected_count}/{len(group)} recordings detected"
    )

# ============================================================
# 8. SAVE RESULTS
# ============================================================

pd.DataFrame(fault_results).to_csv(
    OUTPUT_DIR / "fault_type_detection_results.csv",
    index=False
)

recording_df.to_csv(
    OUTPUT_DIR / "fault_recording_detection_results.csv",
    index=False
)

print("\nSaved:")
print("results/fault_type_detection_results.csv")
print("results/fault_recording_detection_results.csv")

print("\nFEATURE SCORING COMPLETED.")
