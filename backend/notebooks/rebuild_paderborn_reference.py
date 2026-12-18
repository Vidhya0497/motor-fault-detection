
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT / "data/paderborn/processed/unseen_bearing_evaluation"
)

MODEL_FILE = PROJECT / "data/models/cwru_source_model.pth"

OUTPUT_FILE = (
    PROJECT / "data/models/paderborn_healthy_reference.npz"
)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"
K003_SPLIT_FILE = DATA_DIR / "k003_calibration_split.csv"

BATCH_SIZE = 256
THRESHOLD_PERCENTILE = 99

EXPECTED_THRESHOLD = 155.215256
THRESHOLD_TOLERANCE = 0.01

DEVICE = torch.device("cpu")

print("Device:", DEVICE)


# ==================================================
# 2. CNN ARCHITECTURE
# ==================================================

class BearingCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ==================================================
# 3. LOAD FROZEN CWRU CNN
# ==================================================

print("\nLoading original CWRU CNN...")

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=False
)

state_dict = checkpoint.get(
    "model_state_dict",
    checkpoint
)

model = BearingCNN().to(DEVICE)
model.load_state_dict(state_dict)
model.eval()

print("Original CWRU CNN loaded.")


# ==================================================
# 4. FEATURE EXTRACTION
# ==================================================

def extract_features(X):

    batches = []

    model.eval()

    with torch.no_grad():

        for start in range(0, len(X), BATCH_SIZE):

            batch = torch.tensor(
                X[start:start + BATCH_SIZE, None, :],
                dtype=torch.float32,
                device=DEVICE
            )

            features = model.features(batch)
            features = features.flatten(start_dim=1)

            batches.append(features.cpu().numpy())

    if not batches:
        raise ValueError("No windows supplied for feature extraction.")

    return np.concatenate(batches, axis=0)


# ==================================================
# 5. LOAD ORIGINAL PADERBORN DATA
# ==================================================

print("\nLoading Paderborn windows...")

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_FILE)
assignments = pd.read_csv(K003_SPLIT_FILE)

assert len(X) == len(metadata), (
    "Signal and metadata counts do not match."
)

assert assignments["recording_id"].is_unique, (
    "Duplicate K003 recording assignments found."
)

assignment_map = dict(
    zip(
        assignments["recording_id"],
        assignments["k003_role"]
    )
)

metadata["k003_role"] = metadata["recording_id"].map(
    assignment_map
)


# ==================================================
# 6. RECREATE ORIGINAL DATA PARTITIONS
# ==================================================

fit_mask = (
    (metadata["condition"] == "K002")
    & (metadata["split"] == "healthy_reference_fit")
)

k002_cal_mask = (
    (metadata["condition"] == "K002")
    & (metadata["split"] == "healthy_threshold_calibration")
)

k003_cal_mask = (
    (metadata["condition"] == "K003")
    & (
        metadata["k003_role"]
        == "target_healthy_calibration"
    )
)

# Verify exact expected partition sizes.
assert fit_mask.sum() == 1939
assert k002_cal_mask.sum() == 984
assert k003_cal_mask.sum() == 750

# Verify recording-level separation.
fit_recordings = set(metadata.loc[fit_mask, "recording_id"])

k002_cal_recordings = set(
    metadata.loc[k002_cal_mask, "recording_id"]
)

k003_cal_recordings = set(
    metadata.loc[k003_cal_mask, "recording_id"]
)

assert fit_recordings.isdisjoint(k002_cal_recordings)
assert fit_recordings.isdisjoint(k003_cal_recordings)
assert k002_cal_recordings.isdisjoint(k003_cal_recordings)

X_fit = X[fit_mask]
X_k002_cal = X[k002_cal_mask]
X_k003_cal = X[k003_cal_mask]

print("\nORIGINAL PARTITIONS")
print("=" * 55)
print("K002 fitting windows:", len(X_fit))
print("K002 calibration windows:", len(X_k002_cal))
print("K003 calibration windows:", len(X_k003_cal))
print(
    "K003 calibration recordings:",
    len(k003_cal_recordings)
)


# ==================================================
# 7. EXTRACT ORIGINAL CNN FEATURES
# ==================================================

print("\nExtracting CNN features...")

F_fit = extract_features(X_fit)
F_k002_cal = extract_features(X_k002_cal)
F_k003_cal = extract_features(X_k003_cal)

print("Fit feature shape:", F_fit.shape)
print("K002 calibration shape:", F_k002_cal.shape)
print("K003 calibration shape:", F_k003_cal.shape)

assert F_fit.shape == (1939, 64)
assert F_k002_cal.shape == (984, 64)
assert F_k003_cal.shape == (750, 64)


# ==================================================
# 8. RECONSTRUCT HEALTHY REFERENCE
# ==================================================

print("\nFitting LedoitWolf healthy reference...")

covariance_model = LedoitWolf()
covariance_model.fit(F_fit)

healthy_mean = covariance_model.location_
precision = covariance_model.precision_

assert healthy_mean.shape == (64,)
assert precision.shape == (64, 64)


# ==================================================
# 9. RECREATE ORIGINAL THRESHOLD
# ==================================================

def mahalanobis_scores(features):

    difference = features - healthy_mean

    scores = np.einsum(
        "bi,ij,bj->b",
        difference,
        precision,
        difference
    )

    return np.maximum(scores, 0)


print("\nCalculating calibration scores...")

k002_scores = mahalanobis_scores(F_k002_cal)
k003_scores = mahalanobis_scores(F_k003_cal)

calibration_scores = np.concatenate([
    k002_scores,
    k003_scores
])

threshold = float(
    np.percentile(
        calibration_scores,
        THRESHOLD_PERCENTILE
    )
)

calibration_far = float(
    np.mean(calibration_scores > threshold)
)

print("\nRECONSTRUCTED THRESHOLD")
print("=" * 55)
print("Calibration windows:", len(calibration_scores))
print("Threshold percentile:", THRESHOLD_PERCENTILE)
print("Reconstructed threshold:", threshold)
print("Original threshold:", EXPECTED_THRESHOLD)
print("Calibration FAR:", calibration_far)

difference = abs(threshold - EXPECTED_THRESHOLD)

print("Absolute threshold difference:", difference)

if difference > THRESHOLD_TOLERANCE:

    raise RuntimeError(
        "Reconstructed threshold does not match the "
        "original threshold within tolerance. "
        "Do not proceed to MFPT evaluation."
    )

print("\nThreshold verification passed.")


# ==================================================
# 10. SAVE REUSABLE REFERENCE ARTIFACT
# ==================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

np.savez_compressed(
    OUTPUT_FILE,

    healthy_mean=healthy_mean.astype(np.float64),

    precision=precision.astype(np.float64),

    threshold=np.array(threshold, dtype=np.float64),

    threshold_percentile=np.array(
        THRESHOLD_PERCENTILE,
        dtype=np.int64
    ),

    calibration_far=np.array(
        calibration_far,
        dtype=np.float64
    ),

    calibration_windows=np.array(
        len(calibration_scores),
        dtype=np.int64
    ),

    feature_dimensions=np.array(
        64,
        dtype=np.int64
    )
)

print("\nREFERENCE ARTIFACT SAVED")
print("=" * 55)
print(OUTPUT_FILE)
print("Healthy mean dimensions:", healthy_mean.shape)
print("Precision matrix dimensions:", precision.shape)
print("Fixed threshold:", threshold)

print("\nPADERBORN REFERENCE RECONSTRUCTION COMPLETED.")
