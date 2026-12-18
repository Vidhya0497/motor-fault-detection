
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT = Path(__file__).resolve().parents[1]

MODEL_FILE = PROJECT / "data/models/cwru_source_model.pth"

REFERENCE_FILE = (
    PROJECT / "data/models/paderborn_healthy_reference.npz"
)

MFPT_DIR = PROJECT / "data/mfpt/processed/evaluation"

DATA_FILE = MFPT_DIR / "mfpt_evaluation_windows.npz"
METADATA_FILE = MFPT_DIR / "mfpt_evaluation_metadata.csv"

OUTPUT_DIR = PROJECT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 256

EXPECTED_THRESHOLD = 155.2152557373047
THRESHOLD_TOLERANCE = 0.001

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

print("Original CWRU CNN loaded successfully.")


# ==================================================
# 4. LOAD FROZEN PADERBORN REFERENCE
# ==================================================

print("\nLoading Paderborn healthy reference...")

reference = np.load(REFERENCE_FILE)

healthy_mean = reference["healthy_mean"]
precision = reference["precision"]

threshold = float(reference["threshold"])
threshold_percentile = int(
    reference["threshold_percentile"]
)

assert healthy_mean.shape == (64,)
assert precision.shape == (64, 64)

assert abs(threshold - EXPECTED_THRESHOLD) < THRESHOLD_TOLERANCE, (
    "Unexpected threshold. Stop evaluation."
)

print("Healthy mean dimensions:", healthy_mean.shape)
print("Precision dimensions:", precision.shape)
print("Threshold percentile:", threshold_percentile)
print("Frozen threshold:", threshold)

print("Paderborn reference loaded successfully.")


# ==================================================
# 5. FEATURE EXTRACTION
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

    if not feature_batches:
        raise ValueError("No MFPT windows available.")

    return np.concatenate(feature_batches, axis=0)


# ==================================================
# 6. MAHALANOBIS ANOMALY SCORING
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


# ==================================================
# 7. LOAD MFPT EVALUATION DATA
# ==================================================

print("\nLoading MFPT evaluation windows...")

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)
y = data["y"].astype(int)

metadata = pd.read_csv(METADATA_FILE)

assert len(X) == len(y) == len(metadata)

assert X.shape[1] == 2048

assert np.isfinite(X).all(), (
    "MFPT data contains non-finite values."
)

assert np.array_equal(
    y,
    metadata["label"].to_numpy(dtype=int)
), "MFPT labels do not match metadata."

assert metadata["recording_id"].nunique() == 20

assert set(np.unique(y)) == {0, 1}

print("MFPT windows:", len(X))
print("Window shape:", X.shape)
print("Unique recordings:", metadata["recording_id"].nunique())
print("Healthy windows:", int((y == 0).sum()))
print("Faulty windows:", int((y == 1).sum()))

print("\nMFPT recording categories:")
print(
    metadata.groupby("condition")["recording_id"]
    .nunique()
)


# ==================================================
# 8. EXTRACT MFPT CNN FEATURES
# ==================================================

print("\nExtracting MFPT CNN features...")

F_mfpt = extract_features(X)

print("MFPT feature shape:", F_mfpt.shape)

assert F_mfpt.shape == (890, 64)


# ==================================================
# 9. CALCULATE ANOMALY SCORES
# ==================================================

print("\nCalculating MFPT anomaly scores...")

scores = mahalanobis_scores(F_mfpt)

predictions = (
    scores > threshold
).astype(int)

print("Anomaly scoring completed.")

print("Minimum score:", float(scores.min()))
print("Maximum score:", float(scores.max()))
print("Mean score:", float(scores.mean()))
print("Frozen threshold:", threshold)


# ==================================================
# 10. WINDOW-LEVEL EVALUATION
# ==================================================

accuracy = accuracy_score(y, predictions)

balanced_accuracy = balanced_accuracy_score(
    y, predictions
)

healthy_recall = recall_score(
    y,
    predictions,
    pos_label=0,
    zero_division=0
)

faulty_recall = recall_score(
    y,
    predictions,
    pos_label=1,
    zero_division=0
)

macro_f1 = f1_score(
    y,
    predictions,
    average="macro",
    zero_division=0
)

auc = roc_auc_score(y, scores)

healthy_far = float(
    np.mean(predictions[y == 0] == 1)
)

cm = confusion_matrix(
    y,
    predictions,
    labels=[0, 1]
)

print("\nMFPT WINDOW-LEVEL RESULTS")
print("=" * 65)

print("Fixed Paderborn threshold:", threshold)
print("Window accuracy:", round(accuracy, 4))
print("Balanced accuracy:", round(balanced_accuracy, 4))
print("Healthy recall:", round(healthy_recall, 4))
print("Fault recall:", round(faulty_recall, 4))
print("Healthy false-alarm rate:", round(healthy_far, 4))
print("Macro F1:", round(macro_f1, 4))
print("ROC AUC:", round(auc, 4))

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(
    classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=["Healthy", "Faulty"],
        zero_division=0
    )
)


# ==================================================
# 11. SAVE WINDOW-LEVEL RESULTS
# ==================================================

window_results = metadata.copy()

window_results["anomaly_score"] = scores
window_results["prediction"] = predictions
window_results["correct"] = (
    window_results["label"]
    == window_results["prediction"]
)

window_file = (
    OUTPUT_DIR / "mfpt_external_window_results.csv"
)

window_results.to_csv(
    window_file,
    index=False
)


# ==================================================
# 12. CATEGORY-LEVEL RESULTS
# ==================================================

print("\nRESULTS BY MFPT CATEGORY")
print("=" * 65)

category_results = []

for category, frame in window_results.groupby("condition"):

    actual = frame["label"].to_numpy(dtype=int)
    predicted = frame["prediction"].to_numpy(dtype=int)

    category_results.append({

        "condition": category,

        "label": int(actual[0]),

        "windows": len(frame),

        "recordings": frame["recording_id"].nunique(),

        "window_accuracy": accuracy_score(
            actual,
            predicted
        ),

        "fault_alarm_fraction": float(
            predicted.mean()
        ),

        "mean_anomaly_score": float(
            frame["anomaly_score"].mean()
        ),

        "median_anomaly_score": float(
            frame["anomaly_score"].median()
        ),

        "min_anomaly_score": float(
            frame["anomaly_score"].min()
        ),

        "max_anomaly_score": float(
            frame["anomaly_score"].max()
        )
    })


category_df = pd.DataFrame(category_results)

print(
    category_df.round(4).to_string(index=False)
)

category_file = (
    OUTPUT_DIR / "mfpt_external_category_results.csv"
)

category_df.to_csv(
    category_file,
    index=False
)


# ==================================================
# 13. RECORDING-LEVEL EVALUATION
# ==================================================

recording_results = (
    window_results.groupby(
        ["recording_id", "condition", "label"],
        as_index=False
    )
    .agg(
        total_windows=("prediction", "size"),

        faulty_window_fraction=("prediction", "mean"),

        mean_anomaly_score=("anomaly_score", "mean"),

        median_anomaly_score=("anomaly_score", "median")
    )
)

# Preserve the original experiment's recording-level rule.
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

recording_healthy_far = float(
    np.mean(
        recording_results.loc[
            recording_results["label"] == 0,
            "predicted_label"
        ] == 1
    )
)

recording_fault_recall = float(
    np.mean(
        recording_results.loc[
            recording_results["label"] == 1,
            "predicted_label"
        ] == 1
    )
)

recording_cm = confusion_matrix(
    recording_results["label"],
    recording_results["predicted_label"],
    labels=[0, 1]
)

print("\nMFPT RECORDING-LEVEL RESULTS")
print("=" * 65)

print("Total recordings:", len(recording_results))
print("Recording accuracy:", round(recording_accuracy, 4))
print(
    "Recording balanced accuracy:",
    round(recording_balanced_accuracy, 4)
)

print(
    "Healthy recording false-alarm rate:",
    round(recording_healthy_far, 4)
)

print(
    "Faulty recording detection rate:",
    round(recording_fault_recall, 4)
)

print("\nRecording confusion matrix:")
print(recording_cm)

print("\nIndividual recording results:")
print(
    recording_results.round(4).to_string(index=False)
)

recording_file = (
    OUTPUT_DIR / "mfpt_external_recording_results.csv"
)

recording_results.to_csv(
    recording_file,
    index=False
)


# ==================================================
# 14. SAVE OVERALL SUMMARY
# ==================================================

summary = pd.DataFrame([{

    "dataset": "MFPT",

    "evaluation_type": "External cross-rig evaluation",

    "model": "Frozen CWRU CNN",

    "reference": "Frozen Paderborn healthy reference",

    "threshold_percentile": threshold_percentile,

    "fixed_threshold": threshold,

    "total_windows": len(X),

    "total_recordings": metadata["recording_id"].nunique(),

    "healthy_windows": int((y == 0).sum()),

    "faulty_windows": int((y == 1).sum()),

    "window_accuracy": accuracy,

    "balanced_accuracy": balanced_accuracy,

    "healthy_recall": healthy_recall,

    "fault_recall": faulty_recall,

    "healthy_false_alarm_rate": healthy_far,

    "macro_f1": macro_f1,

    "roc_auc": auc,

    "recording_accuracy": recording_accuracy,

    "recording_balanced_accuracy": recording_balanced_accuracy,

    "recording_healthy_false_alarm_rate": recording_healthy_far,

    "recording_fault_recall": recording_fault_recall

}])

summary_file = (
    OUTPUT_DIR / "mfpt_external_summary.csv"
)

summary.to_csv(
    summary_file,
    index=False
)


# ==================================================
# 15. FINAL REPORT
# ==================================================

print("\n" + "=" * 65)
print("MFPT EXTERNAL EVALUATION COMPLETED")
print("=" * 65)

print("\nFrozen threshold:", threshold)

print("\nSaved files:")
print(summary_file)
print(window_file)
print(recording_file)
print(category_file)

print(
    "\nIMPORTANT: No MFPT data was used to fit "
    "the CNN, healthy reference or threshold."
)

print("Threshold remained fixed throughout evaluation.")
