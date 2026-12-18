
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT / "data/paderborn/processed/unseen_bearing_evaluation"
MODEL_FILE = PROJECT / "models/cwru_source_model.pth"

OUTPUT_DIR = PROJECT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"

BATCH_SIZE = 256
CALIBRATION_RECORDINGS = 20

PERCENTILES = [95, 97, 98, 99, 99.5]

RANDOM_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]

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
# 3. LOAD MODEL
# ==================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=False
)

state_dict = (
    checkpoint["model_state_dict"]
    if "model_state_dict" in checkpoint
    else checkpoint
)

model = BearingCNN().to(DEVICE)
model.load_state_dict(state_dict)
model.eval()

print("Original CWRU CNN loaded successfully.")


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

    return np.concatenate(batches, axis=0)


# ==================================================
# 5. LOAD DATA AND SPLITS
# ==================================================

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_FILE)

assert len(X) == len(metadata)

fit_mask = (
    (metadata["condition"] == "K002")
    & (metadata["split"] == "healthy_reference_fit")
)

k002_cal_mask = (
    (metadata["condition"] == "K002")
    & (
        metadata["split"]
        == "healthy_threshold_calibration"
    )
)

k003_mask = metadata["condition"] == "K003"

faulty_mask = (
    metadata["condition"].isin(["KA03", "KI03"])
    & (metadata["split"] == "unseen_target_test")
)

k003_recordings = sorted(
    metadata.loc[k003_mask, "recording_id"].unique()
)

assert len(k003_recordings) == 66

F_fit = extract_features(X[fit_mask])
F_k002_cal = extract_features(X[k002_cal_mask])
F_k003 = extract_features(X[k003_mask])
F_faulty = extract_features(X[faulty_mask])

meta_k003 = (
    metadata.loc[k003_mask]
    .copy()
    .reset_index(drop=True)
)

meta_faulty = (
    metadata.loc[faulty_mask]
    .copy()
    .reset_index(drop=True)
)

print("\nFEATURE SHAPES")
print("K002 fit:", F_fit.shape)
print("K002 calibration:", F_k002_cal.shape)
print("K003:", F_k003.shape)
print("Faulty:", F_faulty.shape)


# ==================================================
# 6. FIT HEALTHY REFERENCE
# ==================================================

print("\nFitting healthy reference...")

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


scores_k002 = mahalanobis_scores(F_k002_cal)
scores_k003 = mahalanobis_scores(F_k003)
scores_faulty = mahalanobis_scores(F_faulty)

print("Anomaly scores calculated.")


# ==================================================
# 7. TEST DIFFERENT CALIBRATION PERCENTILES
# ==================================================

all_results = []

print("\nSTARTING THRESHOLD SENSITIVITY TEST")
print("=" * 85)

for run_number, seed in enumerate(RANDOM_SEEDS, start=1):

    rng = np.random.default_rng(seed)

    selected_calibration = set(
        rng.choice(
            k003_recordings,
            size=CALIBRATION_RECORDINGS,
            replace=False
        )
    )

    selected_test = (
        set(k003_recordings) - selected_calibration
    )

    calibration_mask = (
        meta_k003["recording_id"]
        .isin(selected_calibration)
        .to_numpy()
    )

    test_mask = (
        meta_k003["recording_id"]
        .isin(selected_test)
        .to_numpy()
    )

    k003_cal_scores = scores_k003[calibration_mask]
    k003_test_scores = scores_k003[test_mask]

    test_metadata = pd.concat(
        [
            meta_k003.loc[test_mask],
            meta_faulty
        ],
        ignore_index=True
    )

    test_scores = np.concatenate([
        k003_test_scores,
        scores_faulty
    ])

    y_test = test_metadata["label"].to_numpy(dtype=int)

    calibration_scores = np.concatenate([
        scores_k002,
        k003_cal_scores
    ])

    # Verify no recording overlap.
    assert selected_calibration.isdisjoint(selected_test)

    print(f"\nRUN {run_number} | Seed {seed}")

    for percentile in PERCENTILES:

        threshold = np.percentile(
            calibration_scores,
            percentile
        )

        calibration_far = np.mean(
            calibration_scores > threshold
        )

        predictions = (
            test_scores > threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_test, predictions
        )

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

        healthy_far = 1 - healthy_recall

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        auc = roc_auc_score(
            y_test,
            test_scores
        )

        # Recording-level evaluation.
        recording_frame = test_metadata[
            ["recording_id", "condition", "label"]
        ].copy()

        recording_frame["prediction"] = predictions

        recording_results = (
            recording_frame.groupby(
                ["recording_id", "condition", "label"],
                as_index=False
            )
            .agg(
                faulty_window_fraction=("prediction", "mean")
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

        row = {
            "run": run_number,
            "random_seed": seed,
            "percentile": percentile,
            "threshold": threshold,
            "calibration_false_alarm_rate": calibration_far,
            "window_accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "healthy_recall": healthy_recall,
            "faulty_recall": faulty_recall,
            "healthy_false_alarm_rate": healthy_far,
            "macro_f1": macro_f1,
            "roc_auc": auc,
            "recording_accuracy": recording_accuracy,
            "recording_balanced_accuracy": recording_balanced_accuracy
        }

        all_results.append(row)

        print(
            f"Percentile {percentile:5.1f} | "
            f"Threshold {threshold:9.3f} | "
            f"Accuracy {accuracy:.4f} | "
            f"Healthy recall {healthy_recall:.4f} | "
            f"Faulty recall {faulty_recall:.4f} | "
            f"Healthy FAR {healthy_far:.4f}"
        )


# ==================================================
# 8. SUMMARIZE RESULTS
# ==================================================

results_df = pd.DataFrame(all_results)

metric_columns = [
    "threshold",
    "calibration_false_alarm_rate",
    "window_accuracy",
    "balanced_accuracy",
    "healthy_recall",
    "faulty_recall",
    "healthy_false_alarm_rate",
    "macro_f1",
    "roc_auc",
    "recording_accuracy",
    "recording_balanced_accuracy"
]

summary_rows = []

for percentile, frame in results_df.groupby("percentile"):

    for metric in metric_columns:

        summary_rows.append({
            "percentile": percentile,
            "metric": metric,
            "mean": frame[metric].mean(),
            "std": frame[metric].std(),
            "minimum": frame[metric].min(),
            "maximum": frame[metric].max()
        })

summary_df = pd.DataFrame(summary_rows)


# ==================================================
# 9. DISPLAY COMPARISON
# ==================================================

print("\nMEAN RESULTS BY THRESHOLD PERCENTILE")
print("=" * 85)

mean_table = (
    results_df.groupby("percentile")
    [
        [
            "threshold",
            "window_accuracy",
            "balanced_accuracy",
            "healthy_recall",
            "faulty_recall",
            "healthy_false_alarm_rate",
            "macro_f1",
            "recording_accuracy"
        ]
    ]
    .mean()
    .reset_index()
)

print(mean_table.round(4).to_string(index=False))


# ==================================================
# 10. SAVE RESULTS
# ==================================================

results_file = (
    OUTPUT_DIR / "threshold_sensitivity_runs.csv"
)

summary_file = (
    OUTPUT_DIR / "threshold_sensitivity_summary.csv"
)

results_df.to_csv(results_file, index=False)
summary_df.to_csv(summary_file, index=False)

print("\nSAVED FILES")
print(results_file)
print(summary_file)

print("\nTHRESHOLD SENSITIVITY TEST COMPLETED")
