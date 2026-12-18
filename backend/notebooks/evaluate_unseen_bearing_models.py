
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    f1_score
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT / "data/paderborn/processed/unseen_bearing_evaluation"
)

MODEL_DIR = PROJECT / "models"

RESULT_DIR = PROJECT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"

MODEL_FILES = {
    "Original_CWRU": MODEL_DIR / "cwru_source_model.pth",
    "BatchNorm_Adapted": MODEL_DIR / "paderborn_bn_adapted_model.pth",
    "Deep_CORAL_Adapted": MODEL_DIR / "paderborn_coral_adapted_model.pth",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Evaluation device:", DEVICE)


# --------------------------------------------------
# CNN ARCHITECTURE
# Must match original training architecture.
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


# --------------------------------------------------
# LOAD MODEL CHECKPOINT
# Supports a state_dict or a checkpoint dictionary.
# --------------------------------------------------

def load_model(model_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise ValueError("Unsupported checkpoint format")

    model = BearingCNN().to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    return model


# --------------------------------------------------
# LOAD UNSEEN DATASET
# --------------------------------------------------

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_FILE)

assert len(X) == len(metadata)

test_mask = (
    metadata["split"].values == "unseen_target_test"
)

X_test = X[test_mask]

test_metadata = (
    metadata.loc[test_mask]
    .reset_index(drop=True)
    .copy()
)

y_test = test_metadata["label"].to_numpy(dtype=np.int64)

X_test_tensor = torch.tensor(
    X_test[:, None, :],
    dtype=torch.float32
).to(DEVICE)

print("\nUNSEEN-BEARING TEST DATA")
print("=" * 65)

print("Test recordings:",
      test_metadata["recording_id"].nunique())

print("Test windows:", len(X_test))

print("\nTest windows by group:")
print(test_metadata["condition"].value_counts())

print("\nActual labels:")
print(
    test_metadata["label"]
    .value_counts()
    .sort_index()
    .rename(index={0: "Healthy", 1: "Faulty"})
)


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

all_metrics = []
all_window_results = []
all_recording_results = []

for model_name, model_path in MODEL_FILES.items():

    print("\n" + "=" * 65)
    print("EVALUATING:", model_name)
    print("=" * 65)

    try:
        model = load_model(model_path)

        with torch.no_grad():
            logits = model(X_test_tensor)

            predictions = (
                logits.argmax(dim=1)
                .cpu()
                .numpy()
            )

        # Window-level metrics.
        accuracy = accuracy_score(y_test, predictions)

        balanced_accuracy = balanced_accuracy_score(
            y_test, predictions
        )

        healthy_recall = recall_score(
            y_test, predictions,
            pos_label=0,
            zero_division=0
        )

        faulty_recall = recall_score(
            y_test, predictions,
            pos_label=1,
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )

        cm = confusion_matrix(
            y_test, predictions,
            labels=[0, 1]
        )

        print("\nWindow-level results")
        print("Accuracy:", round(accuracy, 4))
        print("Balanced accuracy:", round(balanced_accuracy, 4))
        print("Healthy recall:", round(healthy_recall, 4))
        print("Faulty recall:", round(faulty_recall, 4))
        print("Macro F1:", round(macro_f1, 4))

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

        # Save individual window predictions.
        window_results = test_metadata.copy()
        window_results["model"] = model_name
        window_results["prediction"] = predictions

        all_window_results.append(window_results)

        # Recording-level majority voting.
        recording_results = (
            window_results.groupby(
                ["recording_id", "condition", "label"],
                as_index=False
            )
            .agg(
                predicted_label=(
                    "prediction",
                    lambda values: int(
                        values.mean() >= 0.5
                    )
                ),
                total_windows=("prediction", "size"),
                faulty_window_fraction=(
                    "prediction", "mean"
                )
            )
        )

        recording_accuracy = accuracy_score(
            recording_results["label"],
            recording_results["predicted_label"]
        )

        recording_balanced_accuracy = balanced_accuracy_score(
            recording_results["label"],
            recording_results["predicted_label"]
        )

        print("\nRecording-level results")
        print("Recording accuracy:", round(recording_accuracy, 4))
        print(
            "Recording balanced accuracy:",
            round(recording_balanced_accuracy, 4)
        )

        print("\nRecording results by group:")

        print(
            recording_results.groupby("condition").apply(
                lambda group: pd.Series({
                    "recordings": len(group),
                    "correct": int(
                        (
                            group["label"]
                            == group["predicted_label"]
                        ).sum()
                    ),
                    "accuracy": accuracy_score(
                        group["label"],
                        group["predicted_label"]
                    )
                }),
                include_groups=False
            )
        )

        recording_results["model"] = model_name
        all_recording_results.append(recording_results)

        all_metrics.append({
            "model": model_name,
            "window_accuracy": accuracy,
            "window_balanced_accuracy": balanced_accuracy,
            "healthy_recall": healthy_recall,
            "faulty_recall": faulty_recall,
            "macro_f1": macro_f1,
            "recording_accuracy": recording_accuracy,
            "recording_balanced_accuracy": (
                recording_balanced_accuracy
            ),
            "healthy_window_false_alarm_rate": (
                1 - healthy_recall
            )
        })

    except Exception as exc:
        print("\nMODEL EVALUATION FAILED")
        print(type(exc).__name__, str(exc))


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

if all_metrics:

    metrics_df = pd.DataFrame(all_metrics)

    metrics_df.to_csv(
        RESULT_DIR / "unseen_bearing_model_comparison.csv",
        index=False
    )

    pd.concat(
        all_window_results,
        ignore_index=True
    ).to_csv(
        RESULT_DIR / "unseen_bearing_window_results.csv",
        index=False
    )

    pd.concat(
        all_recording_results,
        ignore_index=True
    ).to_csv(
        RESULT_DIR / "unseen_bearing_recording_results.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        metrics_df.round(4).to_string(index=False)
    )

    print("\nSaved results:")
    print(RESULT_DIR / "unseen_bearing_model_comparison.csv")
    print(RESULT_DIR / "unseen_bearing_window_results.csv")
    print(RESULT_DIR / "unseen_bearing_recording_results.csv")

else:
    print("\nNo models were evaluated successfully.")

print("\nUNSEEN-BEARING EVALUATION COMPLETED")
