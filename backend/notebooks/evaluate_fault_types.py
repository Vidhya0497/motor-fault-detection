
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.covariance import LedoitWolf
from sklearn.metrics import recall_score, roc_auc_score


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT / "data" / "paderborn" / "processed"
    / "unseen_bearing_evaluation"
)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"
K003_SPLIT_FILE = DATA_DIR / "k003_calibration_split.csv"

MODEL_FILE = PROJECT / "models" / "cwru_source_model.pth"

RESULTS_DIR = PROJECT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 256
REFERENCE_SECONDS = 30
PERCENTILE = 99

SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]

DEVICE = torch.device("cpu")


# ============================================================
# CNN ARCHITECTURE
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
        return self.classifier(
            self.features(x).flatten(start_dim=1)
        )


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading trained CWRU CNN...")

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=False,
)

model = BearingCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def extract_features(X):

    output = []

    with torch.no_grad():

        for start in range(0, len(X), BATCH_SIZE):

            batch = torch.tensor(
                X[start:start + BATCH_SIZE, None, :],
                dtype=torch.float32,
                device=DEVICE,
            )

            features = model.features(batch)

            output.append(
                features.flatten(start_dim=1).cpu().numpy()
            )

    return np.concatenate(output, axis=0)


# ============================================================
# LOAD DATA AND SPLITS
# ============================================================

print("\nLoading data...")

X = np.load(DATA_FILE)["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_FILE)
assignments = pd.read_csv(K003_SPLIT_FILE)

assert len(X) == len(metadata)

metadata["k003_role"] = metadata["recording_id"].map(
    dict(zip(
        assignments["recording_id"],
        assignments["k003_role"],
    ))
)


# Healthy reference fitting data

fit_mask = (
    (metadata.condition == "K002")
    & (metadata.split == "healthy_reference_fit")
)


# Independent K002 calibration data

k002_cal_mask = (
    (metadata.condition == "K002")
    & (metadata.split == "healthy_threshold_calibration")
)


# K003 healthy target calibration data

k003_cal_mask = (
    (metadata.condition == "K003")
    & (metadata.k003_role == "target_healthy_calibration")
)


# Final healthy and faulty test data

test_mask = (
    (
        (metadata.condition == "K003")
        & (metadata.k003_role == "final_healthy_test")
    )
    |
    (
        metadata.condition.isin(["KA03", "KI03"])
        & (metadata.split == "unseen_target_test")
    )
)

fit_meta = metadata.loc[fit_mask].copy()

meta_test = metadata.loc[test_mask].copy()

print("Reference recordings:", fit_meta.recording_id.nunique())
print("K002 calibration windows:", k002_cal_mask.sum())
print("K003 calibration windows:", k003_cal_mask.sum())
print("Final test windows:", len(meta_test))


# ============================================================
# RECORDING DURATION
# ============================================================

recording_info = (
    fit_meta.groupby("recording_id")
    .agg(
        start=("start_sample", "min"),
        end=("end_sample", "max"),
    )
    .reset_index()
)

recording_info["duration"] = (
    recording_info["end"] - recording_info["start"]
) / 12000


# ============================================================
# EXTRACT CNN FEATURES
# ============================================================

print("\nExtracting CNN features...")

F_all = extract_features(X)

F_k002_cal = F_all[k002_cal_mask]
F_k003_cal = F_all[k003_cal_mask]
F_test = F_all[test_mask]

print("Feature extraction completed.")


# ============================================================
# TEST GROUP MASKS
# ============================================================

test_conditions = meta_test["condition"].to_numpy()

healthy_mask = test_conditions == "K003"
outer_mask = test_conditions == "KA03"
inner_mask = test_conditions == "KI03"

assert healthy_mask.sum() > 0
assert outer_mask.sum() > 0
assert inner_mask.sum() > 0

print("\nTEST GROUP COUNTS")
print("Healthy K003:", healthy_mask.sum())
print("Outer race KA03:", outer_mask.sum())
print("Inner race KI03:", inner_mask.sum())


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_seed(seed):

    print("\n" + "=" * 70)
    print("SEED:", seed)
    print("=" * 70)

    shuffled = recording_info.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)

    selected_ids = []
    actual_seconds = 0.0

    for _, row in shuffled.iterrows():

        if actual_seconds >= REFERENCE_SECONDS:
            break

        selected_ids.append(row.recording_id)
        actual_seconds += row.duration

    if actual_seconds < REFERENCE_SECONDS:
        raise ValueError("Insufficient healthy reference data.")

    selected_mask = fit_meta["recording_id"].isin(selected_ids)

    selected_indices = fit_meta.index[selected_mask].to_numpy()

    F_fit = F_all[selected_indices]

    # Fit healthy reference distribution

    covariance = LedoitWolf()
    covariance.fit(F_fit)

    mean = covariance.location_
    precision = covariance.precision_

    def score(F):

        difference = F - mean

        return np.maximum(
            np.einsum(
                "bi,ij,bj->b",
                difference,
                precision,
                difference,
            ),
            0,
        )

    # Threshold calibration

    calibration_scores = np.concatenate([
        score(F_k002_cal),
        score(F_k003_cal),
    ])

    threshold = np.percentile(
        calibration_scores,
        PERCENTILE,
    )

    # Final test scores

    test_scores = score(F_test)

    predictions = (test_scores > threshold).astype(int)

    # Group-specific scores

    healthy_scores = test_scores[healthy_mask]
    outer_scores = test_scores[outer_mask]
    inner_scores = test_scores[inner_mask]

    healthy_predictions = predictions[healthy_mask]
    outer_predictions = predictions[outer_mask]
    inner_predictions = predictions[inner_mask]

    healthy_far = np.mean(healthy_predictions == 1)

    outer_recall = recall_score(
        np.ones(len(outer_predictions), dtype=int),
        outer_predictions,
        zero_division=0,
    )

    inner_recall = recall_score(
        np.ones(len(inner_predictions), dtype=int),
        inner_predictions,
        zero_division=0,
    )

    # AUC compares each fault type separately against K003 healthy.

    outer_auc = roc_auc_score(
        np.concatenate([
            np.zeros(len(healthy_scores)),
            np.ones(len(outer_scores)),
        ]),
        np.concatenate([
            healthy_scores,
            outer_scores,
        ]),
    )

    inner_auc = roc_auc_score(
        np.concatenate([
            np.zeros(len(healthy_scores)),
            np.ones(len(inner_scores)),
        ]),
        np.concatenate([
            healthy_scores,
            inner_scores,
        ]),
    )

    result = {
        "seed": seed,
        "reference_seconds": actual_seconds,
        "reference_recordings": len(selected_ids),
        "reference_windows": len(F_fit),
        "threshold": threshold,
        "calibration_FAR": np.mean(
            calibration_scores > threshold
        ),
        "healthy_FAR": healthy_far,
        "outer_race_recall": outer_recall,
        "inner_race_recall": inner_recall,
        "outer_race_AUC": outer_auc,
        "inner_race_AUC": inner_auc,
    }

    print("Reference duration:", round(actual_seconds, 2))
    print("Reference recordings:", len(selected_ids))
    print("Threshold:", round(threshold, 4))
    print("Healthy FAR:", round(healthy_far, 4))
    print("Outer-race recall:", round(outer_recall, 4))
    print("Inner-race recall:", round(inner_recall, 4))
    print("Outer-race AUC:", round(outer_auc, 4))
    print("Inner-race AUC:", round(inner_auc, 4))

    return result


# ============================================================
# RUN 10 RANDOM SEEDS
# ============================================================

results = []

for seed in SEEDS:

    result = evaluate_seed(seed)

    results.append(result)


# ============================================================
# SAVE INDIVIDUAL RESULTS
# ============================================================

runs_df = pd.DataFrame(results)

runs_file = RESULTS_DIR / "fault_type_runs.csv"

runs_df.to_csv(runs_file, index=False)


# ============================================================
# MEAN AND STANDARD DEVIATION
# ============================================================

metrics = [
    "reference_seconds",
    "reference_recordings",
    "reference_windows",
    "threshold",
    "calibration_FAR",
    "healthy_FAR",
    "outer_race_recall",
    "inner_race_recall",
    "outer_race_AUC",
    "inner_race_AUC",
]

summary_df = runs_df[metrics].agg(["mean", "std"]).T

summary_file = RESULTS_DIR / "fault_type_summary.csv"

summary_df.to_csv(summary_file)


# ============================================================
# DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("PER-FAULT-TYPE EVALUATION SUMMARY")
print("=" * 75)

for metric in metrics:

    mean_value = summary_df.loc[metric, "mean"]
    std_value = summary_df.loc[metric, "std"]

    print(
        f"{metric:25s}: "
        f"{mean_value:.4f} +/- {std_value:.4f}"
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("FAULT-TYPE EVALUATION COMPLETED")
print("=" * 75)

print("Individual results:", runs_file)
print("Summary results:", summary_file)
