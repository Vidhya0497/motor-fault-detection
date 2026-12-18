
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT / "data/combined/processed/combined_windows.npz"
)

SPLIT_PATH = (
    PROJECT / "data/combined/processed/window_splits.csv"
)

OUTPUT_DIR = PROJECT / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

# --------------------------------------------------
# Load data
# --------------------------------------------------

data = np.load(DATA_PATH)

X = data["X_signal"].astype(np.float32)
y = data["y"].astype(np.int64)

metadata = pd.read_csv(SPLIT_PATH)

assert len(X) == len(y) == len(metadata)

# Use only CWRU source training and testing.
train_mask = metadata["split"].values == "source_train"
test_mask = metadata["split"].values == "source_test"

X_train = X[train_mask]
y_train = y[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]

print("\nSOURCE DATA")
print("Training windows:", len(X_train))
print("Testing windows:", len(X_test))

# Add channel dimension: (samples, channels, length)
X_train = torch.tensor(X_train[:, None, :])
y_train = torch.tensor(y_train)

X_test_tensor = torch.tensor(X_test[:, None, :])

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# --------------------------------------------------
# Define 1D CNN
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
        x = self.features(x)
        return self.classifier(x)


model = BearingCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# --------------------------------------------------
# Train
# --------------------------------------------------

print("\nSOURCE MODEL TRAINING")
print("=" * 60)

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        outputs = model(xb)

        loss = criterion(outputs, yb)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(yb)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == yb).sum().item()
        total += len(yb)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Loss: {epoch_loss:.4f} | "
        f"Training accuracy: {epoch_accuracy:.4f}"
    )

# --------------------------------------------------
# Evaluate on held-out CWRU recordings
# --------------------------------------------------

model.eval()

with torch.no_grad():

    logits = model(X_test_tensor.to(device))

    predictions = logits.argmax(dim=1).cpu().numpy()

accuracy = accuracy_score(y_test, predictions)

print("\nCWRU SOURCE TEST RESULTS")
print("=" * 60)

print("Accuracy:", round(accuracy, 4))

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
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

# --------------------------------------------------
# Save original model
# --------------------------------------------------

model_path = OUTPUT_DIR / "cwru_source_model.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_length": 2048,
            "classes": 2
        },
        "seed": SEED,
        "epochs": EPOCHS
    },
    model_path
)

print("\nSaved original model:", model_path)
print("SOURCE MODEL TRAINING COMPLETED")
