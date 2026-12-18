
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import confusion_matrix

# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cpu")

DATA_PATH = ROOT / "data/combined/processed/combined_windows.npz"

METADATA_PATH = (
    ROOT / "data/combined/processed/window_splits.csv"
)

ORIGINAL_MODEL_PATH = ROOT / "models/cwru_source_model.pth"

CORAL_MODEL_PATH = (
    ROOT / "models/paderborn_coral_adapted_model.pth"
)


# ============================================================
# 2. CNN MODEL ARCHITECTURE
# ============================================================

class BearingCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(1, 16, 7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, 5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, 3, padding=1),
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


# ============================================================
# 3. LOAD MODEL CHECKPOINT
# ============================================================

def load_bearing_model(model_path):

    model = BearingCNN().to(DEVICE)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    # Support both checkpoint formats
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

        state = checkpoint["model_state_dict"]

    else:

        state = checkpoint

    model.load_state_dict(state)

    model.eval()

    print("Successfully loaded:", model_path.name)

    return model


# ============================================================
# 4. GET PREDICTION PROBABILITIES
# ============================================================

def inspect_model(model_path, X, y, model_name):

    print("\n" + "=" * 65)
    print(model_name)
    print("=" * 65)

    model = load_bearing_model(model_path)

    x_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).unsqueeze(1)

    all_probabilities = []

    model.eval()

    with torch.no_grad():

        # Process in batches to avoid excessive memory usage
        for start in range(0, len(x_tensor), 256):

            batch = x_tensor[start:start + 256]

            logits = model(batch)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    healthy_prob = probabilities[:, 0]

    faulty_prob = probabilities[:, 1]

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    # Prediction counts
    print("\nPREDICTION COUNTS")

    print("Predicted healthy:", np.sum(predictions == 0))

    print("Predicted faulty:", np.sum(predictions == 1))

    # Healthy probability statistics
    print("\nHEALTHY PROBABILITY STATISTICS")

    print("Minimum:", np.min(healthy_prob))

    print("Maximum:", np.max(healthy_prob))

    print("Mean:", np.mean(healthy_prob))

    print("Median:", np.median(healthy_prob))

    # Actual healthy and faulty groups
    print("\nPROBABILITY BY ACTUAL CONDITION")

    for actual_label, label_name in [
        (0, "HEALTHY"),
        (1, "FAULTY")
    ]:

        mask = (y == actual_label)

        print("\nActual", label_name, "windows")

        print("Count:", np.sum(mask))

        print(
            "Mean healthy probability:",
            np.mean(healthy_prob[mask])
        )

        print(
            "Mean faulty probability:",
            np.mean(faulty_prob[mask])
        )

    # Confusion matrix
    print("\nCONFUSION MATRIX")

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    print(cm)

    return healthy_prob, faulty_prob


# ============================================================
# 5. LOAD DATASET
# ============================================================

print("\nCORAL PREDICTION INSPECTION")

print("=" * 65)

data = np.load(DATA_PATH)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_PATH)

print("\nDataset loaded successfully.")

print("Total windows:", len(X))

print("Metadata columns:", metadata.columns.tolist())


# ============================================================
# 6. SELECT UNTOUCHED PADERBORN TEST DATA
# ============================================================

mask = (

    (metadata["domain"] == "paderborn") &

    (metadata["split"] == "target_test")
)

X_test = X[mask]

y_test = metadata.loc[
    mask,
    "label"
].to_numpy(dtype=np.int64)

print("\nTARGET TEST DATA")

print("Test windows:", len(X_test))

print("Healthy:", np.sum(y_test == 0))

print("Faulty:", np.sum(y_test == 1))


# ============================================================
# 7. INSPECT ORIGINAL CWRU MODEL
# ============================================================

original_healthy, original_faulty = inspect_model(

    ORIGINAL_MODEL_PATH,

    X_test,

    y_test,

    "ORIGINAL CWRU MODEL"
)


# ============================================================
# 8. INSPECT CORAL-ADAPTED MODEL
# ============================================================

coral_healthy, coral_faulty = inspect_model(

    CORAL_MODEL_PATH,

    X_test,

    y_test,

    "CORAL ADAPTED MODEL"
)


# ============================================================
# 9. COMPARE BOTH MODELS
# ============================================================

print("\n" + "=" * 65)

print("ORIGINAL MODEL VS CORAL MODEL")

print("=" * 65)

print(
    "\nMean absolute healthy-probability change:",
    np.mean(
        np.abs(coral_healthy - original_healthy)
    )
)

print(
    "Mean absolute faulty-probability change:",
    np.mean(
        np.abs(coral_faulty - original_faulty)
    )
)

print(
    "\nOriginal mean healthy probability:",
    np.mean(original_healthy)
)

print(
    "CORAL mean healthy probability:",
    np.mean(coral_healthy)
)

print(
    "\nOriginal mean faulty probability:",
    np.mean(original_faulty)
)

print(
    "CORAL mean faulty probability:",
    np.mean(coral_faulty)
)


# ============================================================
# 10. FINAL STATUS
# ============================================================

print("\n" + "=" * 65)

print("PREDICTION INSPECTION COMPLETED")

print("=" * 65)
