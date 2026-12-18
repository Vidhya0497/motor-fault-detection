
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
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

BASELINE_MODEL = PROJECT / "models/cwru_source_model.pth"

BASELINE_RESULTS = (
    PROJECT / "results/paderborn_baseline_window_results.csv"
)

OUTPUT_DIR = PROJECT / "models"
RESULT_DIR = PROJECT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# Same CNN architecture as original model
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
# Load original model
# --------------------------------------------------

checkpoint = torch.load(
    BASELINE_MODEL,
    map_location=device,
    weights_only=True
)

model = BearingCNN().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("Original CWRU model loaded.")
print("Device:", device)

# --------------------------------------------------
# Load data and split information
# --------------------------------------------------

data = np.load(DATA_PATH)

X = data["X_signal"].astype(np.float32)
y = data["y"].astype(np.int64)

metadata = pd.read_csv(SPLIT_PATH)

assert len(X) == len(y) == len(metadata)

adapt_mask = (
    (metadata["domain"] == "paderborn") &
    (metadata["split"] == "target_adaptation")
).to_numpy()

test_mask = (
    (metadata["domain"] == "paderborn") &
    (metadata["split"] == "target_test")
).to_numpy()

X_adapt = torch.tensor(X[adapt_mask, None, :])
X_test = torch.tensor(X[test_mask, None, :])

y_test = y[test_mask]

adapt_metadata = metadata.loc[adapt_mask].copy()
test_metadata = metadata.loc[test_mask].copy()

# --------------------------------------------------
# Verify adaptation data are healthy only
# --------------------------------------------------

assert adapt_metadata["label"].eq(0).all()

print("\nTARGET ADAPTATION DATA")
print("Adaptation windows:", len(X_adapt))
print(
    "Adaptation recordings:",
    adapt_metadata["recording_id"].nunique()
)
print("Adaptation labels: healthy only")

# --------------------------------------------------
# Batch Normalization recalibration
# --------------------------------------------------

print("\nBATCH NORMALIZATION ADAPTATION")
print("=" * 60)

# Training mode updates BatchNorm running statistics.
# No gradients or optimizer updates are performed.
model.train()

with torch.no_grad():
    model(X_adapt.to(device))

# Switch back to evaluation mode.
model.eval()

print("BatchNorm statistics recalibrated.")
print("Model weights were not trained or fine-tuned.")

# --------------------------------------------------
# Save adapted model
# --------------------------------------------------

adapted_model_path = OUTPUT_DIR / "paderborn_bn_adapted_model.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "adaptation_method": "BatchNorm recalibration",
        "adaptation_domain": "Paderborn",
        "adaptation_data": "Healthy-only target adaptation recordings",
        "adaptation_windows": len(X_adapt)
    },
    adapted_model_path
)

print("Saved adapted model:", adapted_model_path)

# --------------------------------------------------
# Evaluate adapted model on untouched target test data
# --------------------------------------------------

print("\nADAPTED MODEL EVALUATION")
print("=" * 60)

predictions = []

BATCH_SIZE = 128

with torch.no_grad():

    for start in range(0, len(X_test), BATCH_SIZE):

        xb = X_test[start:start + BATCH_SIZE].to(device)

        logits = model(xb)

        batch_predictions = logits.argmax(dim=1)

        predictions.extend(
            batch_predictions.cpu().numpy()
        )

predictions = np.asarray(predictions)

accuracy = accuracy_score(y_test, predictions)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    predictions
)

print("Window-level accuracy:", round(accuracy, 4))
print(
    "Balanced accuracy:",
    round(balanced_accuracy, 4)
)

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

print("Confusion matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )
)

# --------------------------------------------------
# Recording-level majority voting
# --------------------------------------------------

test_results = test_metadata.copy()

test_results["true_label"] = y_test
test_results["predicted_label"] = predictions

recording_results = []

for recording_id, group in test_results.groupby("recording_id"):

    true_label = int(group["true_label"].iloc[0])

    predicted_label = int(
        group["predicted_label"].value_counts().idxmax()
    )

    recording_results.append({
        "recording_id": recording_id,
        "condition": group["condition"].iloc[0],
        "true_label": true_label,
        "predicted_label": predicted_label,
        "windows": len(group),
        "correct": predicted_label == true_label
    })

recording_df = pd.DataFrame(recording_results)

recording_accuracy = accuracy_score(
    recording_df["true_label"],
    recording_df["predicted_label"]
)

print("\nRECORDING-LEVEL RESULTS")
print("=" * 60)

print("Recording accuracy:", round(recording_accuracy, 4))

print(
    confusion_matrix(
        recording_df["true_label"],
        recording_df["predicted_label"],
        labels=[0, 1]
    )
)

print("\nResults by condition:")

print(
    recording_df.groupby("condition")["correct"].agg(
        ["count", "sum", "mean"]
    )
)

# --------------------------------------------------
# Compare against original baseline
# --------------------------------------------------

baseline_df = pd.read_csv(BASELINE_RESULTS)

comparison = test_results[
    ["window_id", "true_label", "predicted_label"]
].rename(
    columns={"predicted_label": "adapted_prediction"}
).merge(
    baseline_df[["window_id", "predicted_label"]].rename(
        columns={"predicted_label": "baseline_prediction"}
    ),
    on="window_id",
    how="inner",
    validate="one_to_one"
)

assert len(comparison) == len(test_results)

baseline_accuracy = accuracy_score(
    comparison["true_label"],
    comparison["baseline_prediction"]
)

adapted_accuracy = accuracy_score(
    comparison["true_label"],
    comparison["adapted_prediction"]
)

print("\nBASELINE VS ADAPTED COMPARISON")
print("=" * 60)

print("Original baseline accuracy:", round(baseline_accuracy, 4))
print("Adapted model accuracy:", round(adapted_accuracy, 4))

print(
    "Accuracy change:",
    round(adapted_accuracy - baseline_accuracy, 4)
)

print(
    "Baseline balanced accuracy:",
    round(
        balanced_accuracy_score(
            comparison["true_label"],
            comparison["baseline_prediction"]
        ),
        4
    )
)

print(
    "Adapted balanced accuracy:",
    round(
        balanced_accuracy_score(
            comparison["true_label"],
            comparison["adapted_prediction"]
        ),
        4
    )
)

# --------------------------------------------------
# Save evaluation results
# --------------------------------------------------

recording_df.to_csv(
    RESULT_DIR / "paderborn_bn_adapted_recording_results.csv",
    index=False
)

comparison.to_csv(
    RESULT_DIR / "paderborn_bn_adaptation_comparison.csv",
    index=False
)

print("\nSaved recording-level results.")
print("Saved baseline comparison.")
print("BATCH NORMALIZATION ADAPTATION COMPLETED.")
