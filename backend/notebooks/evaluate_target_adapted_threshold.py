
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT
    / "data/paderborn/processed/unseen_bearing_evaluation"
)

MODEL_FILE = PROJECT / "models/cwru_source_model.pth"

OUTPUT_DIR = PROJECT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"
K003_SPLIT_FILE = DATA_DIR / "k003_calibration_split.csv"

BATCH_SIZE = 256
THRESHOLD_PERCENTILE = 99

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Evaluation device:", DEVICE)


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
# 3. LOAD ORIGINAL CWRU CNN
# ==================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=False
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

model = BearingCNN().to(DEVICE)
model.load_state_dict(state_dict)
model.eval()

print("Original CWRU CNN loaded successfully.")


# ==================================================
# 4. FEATURE EXTRACTION
# ==================================================

def extract_features(X):

    feature_batches = []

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

            feature_batches.append(
                features.cpu().numpy()
            )

    return np.concatenate(feature_batches, axis=0)


# ==================================================
# 5. LOAD DATA AND RECORDING ASSIGNMENTS
# ==================================================

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_FILE)

k003_assignments = pd.read_csv(K003_SPLIT_FILE)

assert len(X) == len(metadata), (
    "Signal and metadata row counts do not match."
)

assert k003_assignments["recording_id"].is_unique, (
    "K003 assignment file contains duplicate recording IDs."
)

# Map the K003 recording-level role to every window.
assignment_map = dict(
    zip(
        k003_assignments["recording_id"],
        k003_assignments["k003_role"]
    )
)

metadata["k003_role"] = metadata["recording_id"].map(
    assignment_map
)

# K002 healthy reference fitting data
fit_mask = (
    (metadata["condition"] == "K002")
    & (metadata["split"] == "healthy_reference_fit")
)

# K002 independent threshold calibration data
k002_cal_mask = (
    (metadata["condition"] == "K002")
    & (
        metadata["split"]
        == "healthy_threshold_calibration"
    )
)

# K003 target-domain calibration data
k003_cal_mask = (
    (metadata["condition"] == "K003")
    & (
        metadata["k003_role"]
        == "target_healthy_calibration"
    )
)

# Final test: remaining K003 healthy recordings and all faulty groups
k003_test_mask = (
    (metadata["condition"] == "K003")
    & (
        metadata["k003_role"]
        == "final_healthy_test"
    )
)

faulty_test_mask = (
    metadata["condition"].isin(["KA03", "KI03"])
    & (
        metadata["split"] == "unseen_target_test"
    )
)

test_mask = k003_test_mask | faulty_test_mask

# Verify expected split membership
assert not (
    set(metadata.loc[k003_cal_mask, "recording_id"])
    & set(metadata.loc[test_mask, "recording_id"])
), "K003 calibration and test recordings overlap."

X_fit = X[fit_mask]
X_k002_cal = X[k002_cal_mask]
X_k003_cal = X[k003_cal_mask]
X_test = X[test_mask]

meta_test = metadata.loc[test_mask].copy().reset_index(drop=True)

y_test = meta_test["label"].to_numpy(dtype=int)

print("\nDATA SPLITS")
print("=" * 65)

print("K002 healthy fitting windows:", len(X_fit))
print("K002 calibration windows:", len(X_k002_cal))
print("K003 target calibration windows:", len(X_k003_cal))
print("Final unseen test windows:", len(X_test))

print("\nFinal test recordings:")
print(meta_test.groupby("condition")["recording_id"].nunique())

print("\nFinal test windows:")
print(meta_test["condition"].value_counts())


# ==================================================
# 6. EXTRACT CNN FEATURES
# ==================================================

print("\nExtracting CNN features...")

F_fit = extract_features(X_fit)
F_k002_cal = extract_features(X_k002_cal)
F_k003_cal = extract_features(X_k003_cal)
F_test = extract_features(X_test)

print("Fit features:", F_fit.shape)
print("K002 calibration features:", F_k002_cal.shape)
print("K003 calibration features:", F_k003_cal.shape)
print("Test features:", F_test.shape)


# ==================================================
# 7. FIT HEALTHY REFERENCE USING K002
# ==================================================

print("\nFitting healthy reference using K002...")

covariance_model = LedoitWolf()
covariance_model.fit(F_fit)

healthy_mean = covariance_model.location_
precision = covariance_model.precision_


def mahalanobis_scores(features):

    difference = features - healthy_mean

    scores = np.einsum(
        "bi,ij,bj->b",
        difference,
        precision,
        difference
    )

    return np.maximum(scores, 0)


# ==================================================
# 8. TARGET-DOMAIN THRESHOLD CALIBRATION
# ==================================================

k002_cal_scores = mahalanobis_scores(F_k002_cal)
k003_cal_scores = mahalanobis_scores(F_k003_cal)

# Combine independent healthy calibration scores.
calibration_scores = np.concatenate([
    k002_cal_scores,
    k003_cal_scores
])

threshold = np.percentile(
    calibration_scores,
    THRESHOLD_PERCENTILE
)

calibration_false_alarm = np.mean(
    calibration_scores > threshold
)

print("\nTARGET-DOMAIN THRESHOLD CALIBRATION")
print("=" * 65)

print("K002 calibration windows:", len(k002_cal_scores))
print("K003 calibration windows:", len(k003_cal_scores))
print("Total calibration windows:", len(calibration_scores))

print("Threshold percentile:", THRESHOLD_PERCENTILE)
print("New threshold:", round(float(threshold), 6))

print(
    "Combined calibration false-alarm rate:",
    round(float(calibration_false_alarm), 4)
)

print(
    "K002 calibration alarm rate:",
    round(float(np.mean(k002_cal_scores > threshold)), 4)
)

print(
    "K003 calibration alarm rate:",
    round(float(np.mean(k003_cal_scores > threshold)), 4)
)


# ==================================================
# 9. EVALUATE UNSEEN TEST DATA
# ==================================================

test_scores = mahalanobis_scores(F_test)

predictions = (test_scores > threshold).astype(int)

accuracy = accuracy_score(y_test, predictions)

balanced_accuracy = balanced_accuracy_score(
    y_test, predictions
)

healthy_recall = recall_score(
    y_test,
    predictions,
    pos_label=0,
    zero_division=0
)

faulty_recall = recall_score(
    y_test,
    predictions,
    pos_label=1,
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

auc = roc_auc_score(y_test, test_scores)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

print("\nFINAL UNSEEN-BEARING RESULTS")
print("=" * 65)

print("Threshold:", round(float(threshold), 6))
print("Test windows:", len(y_test))
print("Accuracy:", round(accuracy, 4))
print("Balanced accuracy:", round(balanced_accuracy, 4))
print("Healthy recall:", round(healthy_recall, 4))
print("Faulty recall:", round(faulty_recall, 4))
print("Macro F1:", round(macro_f1, 4))
print("ROC AUC:", round(auc, 4))
print(
    "Healthy false-alarm rate:",
    round(1 - healthy_recall, 4)
)

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Healthy", "Faulty"],
        zero_division=0
    )
)


# ==================================================
# 10. RESULTS BY BEARING GROUP
# ==================================================

window_results = meta_test.copy()

window_results["anomaly_score"] = test_scores
window_results["prediction"] = predictions

print("\nRESULTS BY BEARING GROUP")
print("=" * 65)

group_results = []

for group, frame in window_results.groupby("condition"):

    actual = frame["label"].to_numpy()
    predicted = frame["prediction"].to_numpy()

    group_results.append({
        "condition": group,
        "actual_condition": (
            "Healthy" if actual[0] == 0 else "Faulty"
        ),
        "windows": len(frame),
        "correct_windows": int(
            (actual == predicted).sum()
        ),
        "accuracy": accuracy_score(actual, predicted),
        "alarm_fraction": float(predicted.mean()),
        "mean_anomaly_score": float(
            frame["anomaly_score"].mean()
        )
    })

group_df = pd.DataFrame(group_results)

print(group_df.round(4).to_string(index=False))


# ==================================================
# 11. RECORDING-LEVEL EVALUATION
# ==================================================

recording_results = (
    window_results.groupby(
        ["recording_id", "condition", "label"],
        as_index=False
    )
    .agg(
        total_windows=("prediction", "size"),
        faulty_window_fraction=("prediction", "mean"),
        mean_anomaly_score=("anomaly_score", "mean")
    )
)

recording_results["predicted_label"] = (
    recording_results["faulty_window_fraction"] > 0.50
).astype(int)

recording_accuracy = accuracy_score(
    recording_results["label"],
    recording_results["predicted_label"]
)

recording_balanced_accuracy = balanced_accuracy_score(
    recording_results["label"],
    recording_results["predicted_label"]
)

print("\nRECORDING-LEVEL RESULTS")
print("=" * 65)

print("Recording accuracy:", round(recording_accuracy, 4))
print(
    "Recording balanced accuracy:",
    round(recording_balanced_accuracy, 4)
)

for group, frame in recording_results.groupby("condition"):

    correct = (
        frame["label"] == frame["predicted_label"]
    ).sum()

    group_accuracy = accuracy_score(
        frame["label"],
        frame["predicted_label"]
    )

    print(
        group,
        "| Recordings:", len(frame),
        "| Correct:", int(correct),
        "| Accuracy:", round(group_accuracy, 4)
    )


# ==================================================
# 12. SAVE RESULTS
# ==================================================

window_results.to_csv(
    OUTPUT_DIR / "target_adapted_threshold_window_results.csv",
    index=False
)

recording_results.to_csv(
    OUTPUT_DIR / "target_adapted_threshold_recording_results.csv",
    index=False
)

group_df.to_csv(
    OUTPUT_DIR / "target_adapted_threshold_group_results.csv",
    index=False
)

summary = pd.DataFrame([{
    "threshold_percentile": THRESHOLD_PERCENTILE,
    "threshold": threshold,
    "calibration_windows": len(calibration_scores),
    "calibration_false_alarm_rate": calibration_false_alarm,
    "window_accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "healthy_recall": healthy_recall,
    "faulty_recall": faulty_recall,
    "healthy_false_alarm_rate": 1 - healthy_recall,
    "macro_f1": macro_f1,
    "roc_auc": auc,
    "recording_accuracy": recording_accuracy,
    "recording_balanced_accuracy": recording_balanced_accuracy
}])

summary.to_csv(
    OUTPUT_DIR / "target_adapted_threshold_summary.csv",
    index=False
)

print("\nSaved results:")
print(OUTPUT_DIR / "target_adapted_threshold_summary.csv")
print(OUTPUT_DIR / "target_adapted_threshold_window_results.csv")
print(OUTPUT_DIR / "target_adapted_threshold_recording_results.csv")
print(OUTPUT_DIR / "target_adapted_threshold_group_results.csv")

print("\nTARGET-ADAPTED THRESHOLD EVALUATION COMPLETED")
