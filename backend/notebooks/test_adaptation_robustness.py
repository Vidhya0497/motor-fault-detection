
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

DATA_DIR = (
    PROJECT
    / "data/paderborn/processed/unseen_bearing_evaluation"
)

MODEL_FILE = PROJECT / "models/cwru_source_model.pth"

OUTPUT_DIR = PROJECT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"

BATCH_SIZE = 256
THRESHOLD_PERCENTILE = 99

# Select 20 K003 recordings for calibration in each run.
K003_CALIBRATION_RECORDINGS = 20

# Ten different random selections.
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
# 5. LOAD DATA
# ==================================================

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_FILE)

assert len(X) == len(metadata), (
    "Signal and metadata row counts do not match."
)

# K002 healthy reference fitting recordings
fit_mask = (
    (metadata["condition"] == "K002")
    & (metadata["split"] == "healthy_reference_fit")
)

# K002 independent healthy calibration recordings
k002_cal_mask = (
    (metadata["condition"] == "K002")
    & (
        metadata["split"]
        == "healthy_threshold_calibration"
    )
)

# All K003 healthy recordings.
k003_mask = metadata["condition"] == "K003"

# All KA03 and KI03 faulty test recordings.
faulty_mask = (
    metadata["condition"].isin(["KA03", "KI03"])
    & (metadata["split"] == "unseen_target_test")
)

k003_recordings = sorted(
    metadata.loc[k003_mask, "recording_id"].unique()
)

faulty_recordings = set(
    metadata.loc[faulty_mask, "recording_id"].unique()
)

fit_recordings = set(
    metadata.loc[fit_mask, "recording_id"].unique()
)

k002_cal_recordings = set(
    metadata.loc[k002_cal_mask, "recording_id"].unique()
)

# Verify that K002 fitting and calibration recordings are separate.
assert fit_recordings.isdisjoint(k002_cal_recordings), (
    "K002 fitting and calibration recordings overlap."
)

assert len(k003_recordings) == 66, (
    f"Expected 66 K003 recordings, found {len(k003_recordings)}."
)

assert len(k003_recordings) > K003_CALIBRATION_RECORDINGS

print("\nDATASET CHECK")
print("=" * 65)

print("K002 fitting recordings:", len(fit_recordings))
print("K002 calibration recordings:", len(k002_cal_recordings))
print("Available K003 healthy recordings:", len(k003_recordings))
print("KA03/KI03 faulty recordings:", len(faulty_recordings))

print("\nK003 recordings available for repeated splitting:", len(k003_recordings))


# ==================================================
# 6. EXTRACT FEATURES ONCE
# ==================================================

print("\nExtracting CNN features...")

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

print("K002 fitting features:", F_fit.shape)
print("K002 calibration features:", F_k002_cal.shape)
print("All K003 features:", F_k003.shape)
print("Faulty test features:", F_faulty.shape)


# ==================================================
# 7. FIT HEALTHY REFERENCE
# ==================================================

print("\nFitting K002 healthy reference...")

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


# Calculate scores once. The model and reference stay fixed.
print("Calculating anomaly scores...")

scores_k002_cal = mahalanobis_scores(F_k002_cal)

scores_k003 = mahalanobis_scores(F_k003)

scores_faulty = mahalanobis_scores(F_faulty)


# ==================================================
# 8. REPEATED RECORDING-LEVEL CALIBRATION
# ==================================================

run_results = []
assignment_results = []

print("\nSTARTING ROBUSTNESS EXPERIMENT")
print("=" * 75)

for run_number, seed in enumerate(RANDOM_SEEDS, start=1):

    rng = np.random.default_rng(seed)

    # Randomly select 20 K003 recordings.
    selected_calibration_recordings = set(
        rng.choice(
            k003_recordings,
            size=K003_CALIBRATION_RECORDINGS,
            replace=False
        )
    )

    # Remaining K003 recordings are used for healthy testing.
    selected_test_recordings = (
        set(k003_recordings)
        - selected_calibration_recordings
    )

    # Identify calibration and test windows.
    k003_cal_window_mask = (
        meta_k003["recording_id"]
        .isin(selected_calibration_recordings)
        .to_numpy()
    )

    k003_test_window_mask = (
        meta_k003["recording_id"]
        .isin(selected_test_recordings)
        .to_numpy()
    )

    # Separate K003 calibration scores.
    current_k003_cal_scores = scores_k003[
        k003_cal_window_mask
    ]

    # Combine K002 and K003 healthy calibration scores.
    calibration_scores = np.concatenate([
        scores_k002_cal,
        current_k003_cal_scores
    ])

    # Determine threshold using calibration data only.
    threshold = np.percentile(
        calibration_scores,
        THRESHOLD_PERCENTILE
    )

    calibration_far = np.mean(
        calibration_scores > threshold
    )

    k002_cal_far = np.mean(
        scores_k002_cal > threshold
    )

    k003_cal_far = np.mean(
        current_k003_cal_scores > threshold
    )

    # Final test windows for this run.
    current_k003_test_scores = scores_k003[
        k003_test_window_mask
    ]

    current_k003_test_metadata = (
        meta_k003.loc[k003_test_window_mask]
        .copy()
        .reset_index(drop=True)
    )

    current_test_scores = np.concatenate([
        current_k003_test_scores,
        scores_faulty
    ])

    current_test_metadata = pd.concat(
        [
            current_k003_test_metadata,
            meta_faulty
        ],
        ignore_index=True
    )

    y_test = current_test_metadata[
        "label"
    ].to_numpy(dtype=int)

    predictions = (
        current_test_scores > threshold
    ).astype(int)

    # Verify recording-level separation.
    calibration_ids = selected_calibration_recordings
    test_ids = selected_test_recordings | faulty_recordings

    assert calibration_ids.isdisjoint(test_ids), (
        "Calibration and test recordings overlap."
    )

    # Window-level metrics.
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

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        current_test_scores
    )

    healthy_far = 1 - healthy_recall

    # Recording-level evaluation.
    recording_frame = current_test_metadata[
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

    # Store results for this run.
    result = {
        "run": run_number,
        "random_seed": seed,
        "k003_calibration_recordings": len(
            selected_calibration_recordings
        ),
        "k003_test_recordings": len(
            selected_test_recordings
        ),
        "calibration_windows": len(calibration_scores),
        "test_windows": len(y_test),
        "threshold": threshold,
        "calibration_false_alarm_rate": calibration_far,
        "k002_calibration_false_alarm_rate": k002_cal_far,
        "k003_calibration_false_alarm_rate": k003_cal_far,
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

    run_results.append(result)

    # Save the selected calibration recordings for reproducibility.
    for recording_id in sorted(selected_calibration_recordings):
        assignment_results.append({
            "run": run_number,
            "random_seed": seed,
            "recording_id": recording_id,
            "role": "target_healthy_calibration"
        })

    for recording_id in sorted(selected_test_recordings):
        assignment_results.append({
            "run": run_number,
            "random_seed": seed,
            "recording_id": recording_id,
            "role": "final_healthy_test"
        })

    print(
        f"Run {run_number:02d} | "
        f"Seed: {seed:3d} | "
        f"Threshold: {threshold:9.3f} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Balanced accuracy: {balanced_accuracy:.4f} | "
        f"Healthy recall: {healthy_recall:.4f} | "
        f"Faulty recall: {faulty_recall:.4f} | "
        f"Recording accuracy: {recording_accuracy:.4f}"
    )


# ==================================================
# 9. COMBINE AND SUMMARIZE RESULTS
# ==================================================

results_df = pd.DataFrame(run_results)

assignments_df = pd.DataFrame(assignment_results)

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

summary_df = results_df[metric_columns].agg(
    ["mean", "std", "min", "max"]
).T.reset_index()

summary_df.columns = [
    "metric",
    "mean",
    "std",
    "minimum",
    "maximum"
]


# ==================================================
# 10. DISPLAY RESULTS
# ==================================================

print("\nROBUSTNESS RESULTS — ALL RUNS")
print("=" * 100)

print(
    results_df[
        [
            "run",
            "random_seed",
            "threshold",
            "window_accuracy",
            "balanced_accuracy",
            "healthy_recall",
            "faulty_recall",
            "healthy_false_alarm_rate",
            "recording_accuracy"
        ]
    ].round(4).to_string(index=False)
)

print("\nROBUSTNESS SUMMARY")
print("=" * 75)

print(summary_df.round(4).to_string(index=False))


# ==================================================
# 11. SAVE RESULTS
# ==================================================

results_file = (
    OUTPUT_DIR / "adaptation_robustness_runs.csv"
)

summary_file = (
    OUTPUT_DIR / "adaptation_robustness_summary.csv"
)

assignments_file = (
    OUTPUT_DIR / "adaptation_robustness_assignments.csv"
)

results_df.to_csv(results_file, index=False)

summary_df.to_csv(summary_file, index=False)

assignments_df.to_csv(assignments_file, index=False)


print("\nSAVED FILES")
print("=" * 65)

print(results_file)
print(summary_file)
print(assignments_file)

print("\nADAPTATION ROBUSTNESS TEST COMPLETED")
