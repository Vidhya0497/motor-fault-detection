
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT / "data/combined/processed/combined_windows.npz"
)

SPLIT_PATH = (
    PROJECT / "data/combined/processed/window_splits.csv"
)

SOURCE_MODEL = PROJECT / "models/cwru_source_model.pth"

OUTPUT_DIR = PROJECT / "models"
RESULT_DIR = PROJECT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.00001
CORAL_WEIGHT = 0.1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("CORAL DOMAIN ADAPTATION")
print("=" * 60)
print("Device:", device)

# --------------------------------------------------
# CNN MODEL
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

    def forward_features(self, x):
        return self.features(x).flatten(1)

    def forward(self, x):
        features = self.forward_features(x)
        return self.classifier(features)


# --------------------------------------------------
# CORAL LOSS
# --------------------------------------------------

def coral_loss(source_features, target_features):

    d = source_features.size(1)

    source_centered = (
        source_features - source_features.mean(dim=0)
    )

    target_centered = (
        target_features - target_features.mean(dim=0)
    )

    source_cov = (
        source_centered.T @ source_centered
    ) / (source_features.size(0) - 1)

    target_cov = (
        target_centered.T @ target_centered
    ) / (target_features.size(0) - 1)

    loss = torch.sum(
        (source_cov - target_cov) ** 2
    ) / (4 * d * d)

    return loss


# --------------------------------------------------
# LOAD ORIGINAL SOURCE MODEL
# --------------------------------------------------

checkpoint = torch.load(
    SOURCE_MODEL,
    map_location=device,
    weights_only=True
)

model = BearingCNN().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("\nOriginal CWRU model loaded.")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

data = np.load(DATA_PATH)

X = data["X_signal"].astype(np.float32)
y = data["y"].astype(np.int64)

metadata = pd.read_csv(SPLIT_PATH)

assert len(X) == len(y) == len(metadata)

source_mask = (
    (metadata["domain"] == "cwru") &
    (metadata["split"] == "source_train")
).to_numpy()

adapt_mask = (
    (metadata["domain"] == "paderborn") &
    (metadata["split"] == "target_adaptation")
).to_numpy()

test_mask = (
    (metadata["domain"] == "paderborn") &
    (metadata["split"] == "target_test")
).to_numpy()

X_source = torch.tensor(X[source_mask, None, :])
y_source = torch.tensor(y[source_mask], dtype=torch.long)

X_adapt = torch.tensor(X[adapt_mask, None, :])

X_test = torch.tensor(X[test_mask, None, :])
y_test = y[test_mask]

source_metadata = metadata.loc[source_mask]
adapt_metadata = metadata.loc[adapt_mask]
test_metadata = metadata.loc[test_mask].copy()

assert adapt_metadata["label"].eq(0).all()

print("\nDATA SUMMARY")
print("CWRU source training windows:", len(X_source))
print("Paderborn adaptation windows:", len(X_adapt))
print("Paderborn test windows:", len(X_test))
print(
    "Adaptation recordings:",
    adapt_metadata["recording_id"].nunique()
)

# --------------------------------------------------
# DATA LOADERS
# --------------------------------------------------

source_dataset = TensorDataset(
    X_source,
    y_source
)

target_dataset = TensorDataset(
    X_adapt
)

source_loader = DataLoader(
    source_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

target_loader = DataLoader(
    target_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

# --------------------------------------------------
# CORAL TRAINING
# --------------------------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

classification_loss = nn.CrossEntropyLoss()

print("\nSTARTING CORAL TRAINING")
print("=" * 60)

for epoch in range(EPOCHS):

    model.train()

    # Keep BatchNorm running statistics fixed.
    # This isolates the experiment from the previous
    # BatchNorm recalibration method.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.eval()

    target_iterator = iter(target_loader)

    total_loss = 0.0
    total_classification = 0.0
    total_coral = 0.0
    batches = 0

    for source_batch, source_labels in source_loader:

        try:
            target_batch = next(target_iterator)
        except StopIteration:
            target_iterator = iter(target_loader)
            target_batch = next(target_iterator)

        target_batch = target_batch[0]

        source_batch = source_batch.to(device)
        source_labels = source_labels.to(device)
        target_batch = target_batch.to(device)

        optimizer.zero_grad()

        # Source features and predictions.
        source_features = model.forward_features(
            source_batch
        )

        source_predictions = model.classifier(
            source_features
        )

        # Unlabelled target features.
        target_features = model.forward_features(
            target_batch
        )

        # Preserve source classification ability.
        loss_class = classification_loss(
            source_predictions,
            source_labels
        )

        # Align source and target covariance.
        loss_domain = coral_loss(
            source_features,
            target_features
        )

        loss = (
            loss_class +
            CORAL_WEIGHT * loss_domain
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_classification += loss_class.item()
        total_coral += loss_domain.item()

        batches += 1

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Total loss: {total_loss / batches:.5f} | "
        f"Classification loss: "
        f"{total_classification / batches:.5f} | "
        f"CORAL loss: {total_coral / batches:.5f}"
    )

# --------------------------------------------------
# SAVE ADAPTED MODEL
# --------------------------------------------------

model.eval()

adapted_path = OUTPUT_DIR / "paderborn_coral_adapted_model.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "method": "Deep CORAL",
        "coral_weight": CORAL_WEIGHT,
        "epochs": EPOCHS,
        "adaptation_data": "Healthy-only Paderborn recordings"
    },
    adapted_path
)

print("\nSaved CORAL model:", adapted_path)

# --------------------------------------------------
# EVALUATE ON UNTOUCHED TARGET TEST DATA
# --------------------------------------------------

print("\nCORAL MODEL EVALUATION")
print("=" * 60)

predictions = []

with torch.no_grad():

    for start in range(0, len(X_test), 128):

        xb = X_test[start:start + 128].to(device)

        logits = model(xb)

        predictions.extend(
            logits.argmax(dim=1).cpu().numpy()
        )

predictions = np.asarray(predictions)

accuracy = accuracy_score(y_test, predictions)

balanced = balanced_accuracy_score(
    y_test,
    predictions
)

print("Window accuracy:", round(accuracy, 4))
print("Balanced accuracy:", round(balanced, 4))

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
# RECORDING-LEVEL EVALUATION
# --------------------------------------------------

test_metadata["true_label"] = y_test
test_metadata["predicted_label"] = predictions

recording_results = []

for recording_id, group in test_metadata.groupby(
    "recording_id"
):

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
# SAVE RESULTS
# --------------------------------------------------

recording_df.to_csv(
    RESULT_DIR / "paderborn_coral_recording_results.csv",
    index=False
)

window_results = test_metadata.copy()

window_results.to_csv(
    RESULT_DIR / "paderborn_coral_window_results.csv",
    index=False
)

print("\nSaved recording-level results.")
print("Saved window-level results.")
print("CORAL ADAPTATION COMPLETED.")
