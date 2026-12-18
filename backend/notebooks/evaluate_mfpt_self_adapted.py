
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT = Path(__file__).resolve().parents[1]

MODEL_FILE = PROJECT / "data/models/cwru_source_model.pth"

MFPT_DIR = PROJECT / "data/mfpt/processed/evaluation"

DATA_FILE = MFPT_DIR / "mfpt_evaluation_windows.npz"
METADATA_FILE = MFPT_DIR / "mfpt_evaluation_metadata.csv"

OUTPUT_DIR = PROJECT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 256
THRESHOLD_PERCENTILE = 99

DEVICE = torch.device("cpu")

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
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2),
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
    weights_only=False,
)

state_dict = checkpoint.get(
    "model_state_dict",
    checkpoint,
)

model = BearingCNN().to(DEVICE)
model.load_state_dict(state_dict)
model.eval()

print("Original CWRU CNN loaded successfully.")
print("CNN weights will remain frozen.")


# ==================================================
# 4. LOAD MFPT DATA
# ==================================================

print("\nLoading MFPT evaluation windows...")

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)
y = data["y"].astype(int)

metadata = pd.read_csv(METADATA_FILE)

assert len(X) == len(y) == len(metadata)
assert X.shape[1] == 2048
assert np.isfinite(X).all()

assert np.array_equal(
    y,
    metadata["label"].to_numpy(dtype=int),
)

assert "recording_id" in metadata.columns
assert "condition" in metadata.columns

metadata["recording_id"] = (
    metadata["recording_id"].astype(str)
)

print("MFPT windows:", len(X))
print("Window shape:", X.shape)
print("Unique recordings:", metadata["recording_id"].nunique())

print("\nRecording categories:")
print(
    metadata.groupby("condition")["recording_id"]
    .nunique()
)


# ==================================================
# 5. IDENTIFY HEALTHY AND FAULTY RECORDINGS
# ==================================================

recording_info = (
    metadata.groupby(
        ["recording_id", "condition", "label"]
    )
    .size()
    .reset_index(name="window_count")
)

healthy_recordings = sorted(
    recording_info.loc[
        recording_info["label"] == 0,
        "recording_id",
    ].tolist()
)

faulty_recordings = sorted(
    recording_info.loc[
        recording_info["label"] == 1,
        "recording_id",
    ].tolist()
)

assert len(healthy_recordings) == 3, (
    f"Expected 3 healthy recordings, found {len(healthy_recordings)}"
)

assert len(faulty_recordings) == 17, (
    f"Expected 17 faulty recordings, found {len(faulty_recordings)}"
)

print("\nHealthy recordings:")
for recording in healthy_recordings:
    print(" ", recording)

print("\nFaulty recordings:", len(faulty_recordings))


# ==================================================
# 6. EXTRACT CNN FEATURES ONCE
# ==================================================

def extract_features(X_input):

    feature_batches = []

    model.eval()

    with torch.no_grad():

        for start in range(0, len(X_input), BATCH_SIZE):

            batch = torch.tensor(
                X_input[start:start + BATCH_SIZE, None, :],
                dtype=torch.float32,
                device=DEVICE,
            )

            features = model.features(batch)
            features = features.flatten(start_dim=1)

            feature_batches.append(
                features.cpu().numpy()
            )

    if not feature_batches:
        raise ValueError("No windows available for feature extraction.")

    return np.concatenate(feature_batches, axis=0)


print("\nExtracting frozen CNN features...")

features = extract_features(X)

assert features.shape == (len(X), 64)
assert np.isfinite(features).all()

print("Feature shape:", features.shape)


# ==================================================
# 7. MAHALANOBIS SCORING
# ==================================================

def calculate_scores(features_input, healthy_mean, precision):

    difference = features_input - healthy_mean

    scores = np.einsum(
        "bi,ij,bj->b",
        difference,
        precision,
        difference,
    )

    return np.maximum(scores, 0)


# ==================================================
# 8. THREE-FOLD HEALTHY REFERENCE EXPERIMENT
# ==================================================

window_results_all = []
recording_results_all = []
fold_results = []

print("\nStarting MFPT self-adaptation experiment")
print("=" * 75)

for fold_index in range(3):

    reference_id = healthy_recordings[fold_index]

    calibration_id = healthy_recordings[
        (fold_index + 1) % 3
    ]

    healthy_test_id = healthy_recordings[
        (fold_index + 2) % 3
    ]

    print(f"\nFOLD {fold_index + 1}")
    print("-" * 75)

    print("Reference fitting:", reference_id)
    print("Threshold calibration:", calibration_id)
    print("Healthy testing:", healthy_test_id)
    print("Fault testing recordings:", len(faulty_recordings))

    # ----------------------------------------------
    # Select recording-level partitions
    # ----------------------------------------------

    fit_mask = (
        metadata["recording_id"] == reference_id
    ).to_numpy()

    calibration_mask = (
        metadata["recording_id"] == calibration_id
    ).to_numpy()

    healthy_test_mask = (
        metadata["recording_id"] == healthy_test_id
    ).to_numpy()

    fault_test_mask = (
        metadata["label"] == 1
    ).to_numpy()

    test_mask = healthy_test_mask | fault_test_mask

    assert not np.any(fit_mask & calibration_mask)
    assert not np.any(fit_mask & test_mask)
    assert not np.any(calibration_mask & test_mask)

    assert fit_mask.sum() > 0
    assert calibration_mask.sum() > 0
    assert test_mask.sum() > 0

    # ----------------------------------------------
    # Fit healthy reference using MFPT data
    # ----------------------------------------------

    reference_features = features[fit_mask]

    healthy_reference = LedoitWolf()
    healthy_reference.fit(reference_features)

    healthy_mean = healthy_reference.location_
    precision = healthy_reference.precision_

    assert healthy_mean.shape == (64,)
    assert precision.shape == (64, 64)

    print("Reference windows:", len(reference_features))

    # ----------------------------------------------
    # Calibrate threshold using separate healthy data
    # ----------------------------------------------

    calibration_scores = calculate_scores(
        features[calibration_mask],
        healthy_mean,
        precision,
    )

    threshold = float(
        np.percentile(
            calibration_scores,
            THRESHOLD_PERCENTILE,
        )
    )

    calibration_far = float(
        np.mean(calibration_scores > threshold)
    )

    print("Calibration windows:", len(calibration_scores))
    print("Threshold percentile:", THRESHOLD_PERCENTILE)
    print("MFPT-specific threshold:", threshold)
    print("Calibration FAR:", calibration_far)

    # ----------------------------------------------
    # Evaluate held-out healthy and faulty recordings
    # ----------------------------------------------

    test_indices = np.where(test_mask)[0]

    test_features = features[test_indices]
    y_test = y[test_indices]

    test_metadata = metadata.iloc[test_indices].copy()

    scores = calculate_scores(
        test_features,
        healthy_mean,
        precision,
    )

    predictions = (
        scores > threshold
    ).astype(int)

    # ----------------------------------------------
    # Window-level metrics
    # ----------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    healthy_recall = recall_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    fault_recall = recall_score(
        y_test,
        predictions,
        pos_label=1,
        zero_division=0,
    )

    healthy_far = float(
        np.mean(predictions[y_test == 0] == 1)
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    auc = roc_auc_score(
        y_test,
        scores,
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    print("\nWindow-level results:")
    print("Accuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("Healthy recall:", round(healthy_recall, 4))
    print("Fault recall:", round(fault_recall, 4))
    print("Healthy FAR:", round(healthy_far, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("ROC AUC:", round(auc, 4))
    print("Confusion matrix:")
    print(cm)

    # ----------------------------------------------
    # Save individual window results
    # ----------------------------------------------

    fold_window_results = test_metadata.copy()

    fold_window_results["fold"] = fold_index + 1
    fold_window_results["reference_recording"] = reference_id
    fold_window_results["calibration_recording"] = calibration_id
    fold_window_results["healthy_test_recording"] = healthy_test_id

    fold_window_results["anomaly_score"] = scores
    fold_window_results["threshold"] = threshold
    fold_window_results["prediction"] = predictions

    fold_window_results["correct"] = (
        y_test == predictions
    )

    window_results_all.append(fold_window_results)

    # ----------------------------------------------
    # Recording-level evaluation
    # ----------------------------------------------

    recording_results = (
        fold_window_results.groupby(
            ["recording_id", "condition", "label"],
            as_index=False,
        )
        .agg(
            total_windows=("prediction", "size"),
            faulty_window_fraction=("prediction", "mean"),
            mean_anomaly_score=("anomaly_score", "mean"),
            median_anomaly_score=("anomaly_score", "median"),
        )
    )

    recording_results["fold"] = fold_index + 1

    recording_results["predicted_label"] = (
        recording_results["faulty_window_fraction"] > 0.50
    ).astype(int)

    recording_accuracy = accuracy_score(
        recording_results["label"],
        recording_results["predicted_label"],
    )

    recording_balanced_accuracy = balanced_accuracy_score(
        recording_results["label"],
        recording_results["predicted_label"],
    )

    recording_healthy_far = float(
        np.mean(
            recording_results.loc[
                recording_results["label"] == 0,
                "predicted_label",
            ] == 1
        )
    )

    recording_fault_recall = float(
        np.mean(
            recording_results.loc[
                recording_results["label"] == 1,
                "predicted_label",
            ] == 1
        )
    )

    recording_results_all.append(recording_results)

    print("\nRecording-level results:")
    print("Recording accuracy:", round(recording_accuracy, 4))
    print("Recording balanced accuracy:", round(recording_balanced_accuracy, 4))
    print("Healthy recording FAR:", round(recording_healthy_far, 4))
    print("Faulty recording detection:", round(recording_fault_recall, 4))

    # ----------------------------------------------
    # Store fold summary
    # ----------------------------------------------

    fold_results.append({

        "fold": fold_index + 1,

        "reference_recording": reference_id,
        "calibration_recording": calibration_id,
        "healthy_test_recording": healthy_test_id,

        "reference_windows": int(fit_mask.sum()),
        "calibration_windows": int(calibration_mask.sum()),
        "healthy_test_windows": int(healthy_test_mask.sum()),
        "fault_test_windows": int(fault_test_mask.sum()),

        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold": threshold,
        "calibration_FAR": calibration_far,

        "window_accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "healthy_recall": healthy_recall,
        "fault_recall": fault_recall,
        "healthy_FAR": healthy_far,
        "macro_F1": macro_f1,
        "ROC_AUC": auc,

        "recording_accuracy": recording_accuracy,
        "recording_balanced_accuracy": recording_balanced_accuracy,
        "recording_healthy_FAR": recording_healthy_far,
        "recording_fault_recall": recording_fault_recall,

    })


# ==================================================
# 9. COMBINE AND SAVE RESULTS
# ==================================================

window_results = pd.concat(
    window_results_all,
    ignore_index=True,
)

recording_results = pd.concat(
    recording_results_all,
    ignore_index=True,
)

fold_summary = pd.DataFrame(fold_results)

window_file = (
    OUTPUT_DIR / "mfpt_self_adapted_window_results.csv"
)

recording_file = (
    OUTPUT_DIR / "mfpt_self_adapted_recording_results.csv"
)

fold_file = (
    OUTPUT_DIR / "mfpt_self_adapted_fold_results.csv"
)

window_results.to_csv(window_file, index=False)
recording_results.to_csv(recording_file, index=False)
fold_summary.to_csv(fold_file, index=False)


# ==================================================
# 10. THREE-FOLD SUMMARY
# ==================================================

metric_columns = [
    "threshold",
    "calibration_FAR",
    "window_accuracy",
    "balanced_accuracy",
    "healthy_recall",
    "fault_recall",
    "healthy_FAR",
    "macro_F1",
    "ROC_AUC",
    "recording_accuracy",
    "recording_balanced_accuracy",
    "recording_healthy_FAR",
    "recording_fault_recall",
]

summary_rows = []

for metric in metric_columns:

    summary_rows.append({

        "metric": metric,

        "mean": float(fold_summary[metric].mean()),

        "std": float(fold_summary[metric].std(ddof=1)),

        "minimum": float(fold_summary[metric].min()),

        "maximum": float(fold_summary[metric].max()),

    })

summary = pd.DataFrame(summary_rows)

summary_file = (
    OUTPUT_DIR / "mfpt_self_adapted_summary.csv"
)

summary.to_csv(summary_file, index=False)


# ==================================================
# 11. FINAL REPORT
# ==================================================

print("\n" + "=" * 75)
print("MFPT SELF-ADAPTATION EXPERIMENT COMPLETED")
print("=" * 75)

print("\nFold-level results:")
print(
    fold_summary.round(4).to_string(index=False)
)

print("\nThree-fold mean and standard deviation:")
print(
    summary.round(4).to_string(index=False)
)

print("\nSaved files:")
print(summary_file)
print(fold_file)
print(window_file)
print(recording_file)

print("\nIMPORTANT EXPERIMENT NOTES:")
print("- Frozen original CWRU CNN used in all folds.")
print("- MFPT healthy recordings used for reference fitting and calibration.")
print("- Fitting, calibration and healthy test recordings are separate in each fold.")
print("- All 17 faulty recordings are evaluated in each fold.")
print("- Only three healthy recordings are available.")
print("- Fault recordings are reused across the three folds.")
print("- Results are exploratory and are not three independent external validations.")
print("- The original frozen Paderborn-reference MFPT experiment remains unchanged.")
