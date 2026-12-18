
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT / "data/combined/processed/combined_windows.npz"
)

SPLIT_PATH = (
    PROJECT / "data/combined/processed/window_splits.csv"
)

MODEL_PATH = PROJECT / "models/cwru_source_model.pth"

OUTPUT_DIR = PROJECT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# Define the same CNN architecture
# --------------------------------------------------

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
        return self.classifier(self.features(x))


# --------------------------------------------------
# Load original CWRU model
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model = BearingCNN().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Original CWRU model loaded successfully.")
print("Evaluation device:", device)

# --------------------------------------------------
# Load combined dataset and split information
# --------------------------------------------------

data = np.load(DATA_PATH)

X = data["X_signal"].astype(np.float32)
y = data["y"].astype(np.int64)

metadata = pd.read_csv(SPLIT_PATH)

assert len(X) == len(y) == len(metadata)

target_mask = (
    (metadata["domain"] == "paderborn") &
    (metadata["split"] == "target_test")
).to_numpy()

X_target = torch.tensor(X[target_mask, None, :])
y_target = y[target_mask]

target_metadata = metadata.loc[target_mask].copy()

print("\nPADERBORN TARGET TEST")
print("=" * 60)

print("Test windows:", len(X_target))
print("Test recordings:",
      target_metadata["recording_id"].nunique())

# --------------------------------------------------
# Predict without adaptation
# --------------------------------------------------

all_predictions = []

BATCH_SIZE = 128

with torch.no_grad():

    for start in range(0, len(X_target), BATCH_SIZE):

        xb = X_target[start:start + BATCH_SIZE].to(device)

        logits = model(xb)

        predictions = logits.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

predictions = np.asarray(all_predictions)

# --------------------------------------------------
# Window-level evaluation
# --------------------------------------------------

accuracy = accuracy_score(y_target, predictions)

print("\nUNADAPTED BASELINE RESULTS")
print("=" * 60)

print("Window-level accuracy:", round(accuracy, 4))

print("\nClassification report:")

print(
    classification_report(
        y_target,
        predictions,
        labels=[0, 1],
        target_names=["Healthy", "Faulty"],
        zero_division=0
    )
)

print("Confusion matrix:")
print(
    confusion_matrix(
        y_target,
        predictions,
        labels=[0, 1]
    )
)

# --------------------------------------------------
# Recording-level evaluation
# Majority vote across each recording's windows
# --------------------------------------------------

target_metadata["true_label"] = y_target
target_metadata["predicted_label"] = predictions

recording_results = []

for recording_id, group in target_metadata.groupby(
    "recording_id"
):

    true_labels = group["true_label"].unique()

    if len(true_labels) != 1:
        raise ValueError(
            f"Inconsistent true labels: {recording_id}"
        )

    votes = group["predicted_label"].value_counts()

    # Deterministic tie handling: choose the lowest label.
    predicted_recording_label = int(
        votes.idxmax()
    )

    recording_results.append({
        "recording_id": recording_id,
        "condition": group["condition"].iloc[0],
        "true_label": int(true_labels[0]),
        "predicted_label": predicted_recording_label,
        "windows": len(group),
        "correct": (
            predicted_recording_label == int(true_labels[0])
        )
    })

recording_df = pd.DataFrame(recording_results)

recording_accuracy = accuracy_score(
    recording_df["true_label"],
    recording_df["predicted_label"]
)

print("\nRECORDING-LEVEL RESULTS")
print("=" * 60)

print("Recording accuracy:", round(recording_accuracy, 4))

print("\nRecording-level confusion matrix:")

print(
    confusion_matrix(
        recording_df["true_label"],
        recording_df["predicted_label"],
        labels=[0, 1]
    )
)

print("\nRecording results by condition:")

print(
    recording_df.groupby("condition")["correct"].agg(
        ["count", "sum", "mean"]
    )
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

recording_df.to_csv(
    OUTPUT_DIR / "paderborn_baseline_recording_results.csv",
    index=False
)

window_results = target_metadata.copy()

window_results.to_csv(
    OUTPUT_DIR / "paderborn_baseline_window_results.csv",
    index=False
)

print("\nSaved recording results.")
print("Saved window results.")
print("PADERBORN BASELINE EVALUATION COMPLETED.")
