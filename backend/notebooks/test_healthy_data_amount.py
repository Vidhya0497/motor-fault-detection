
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    roc_auc_score,
)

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
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 256
PERCENTILE = 99
DEVICE = torch.device("cpu")

DURATIONS = {
    "10_seconds": 10,
    "30_seconds": 30,
    "1_minute": 60,
    "2_minutes": 120,
}

SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]

np.random.seed(42)
torch.manual_seed(42)


# ============================================================
# CNN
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
# LOAD TRAINED CNN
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
# LOAD DATA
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

fit_mask = (
    (metadata.condition == "K002")
    & (metadata.split == "healthy_reference_fit")
)

k002_cal_mask = (
    (metadata.condition == "K002")
    & (metadata.split == "healthy_threshold_calibration")
)

k003_cal_mask = (
    (metadata.condition == "K003")
    & (metadata.k003_role == "target_healthy_calibration")
)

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

X_k002_cal = X[k002_cal_mask]
X_k003_cal = X[k003_cal_mask]
X_test = X[test_mask]

meta_test = metadata.loc[test_mask].copy()
y_test = meta_test.label.to_numpy(dtype=int)

print("K002 fitting recordings:", fit_meta.recording_id.nunique())
print("K002 calibration windows:", len(X_k002_cal))
print("K003 calibration windows:", len(X_k003_cal))
print("Final test windows:", len(X_test))


# ============================================================
# RECORDING DURATIONS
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

available_seconds = recording_info["duration"].sum()

print(
    "\nAvailable healthy reference coverage:",
    round(available_seconds, 2),
    "seconds",
)

if available_seconds < max(DURATIONS.values()):
    raise ValueError(
        "Insufficient healthy reference data for the largest duration."
    )


# ============================================================
# PRECOMPUTE CNN FEATURES
# ============================================================

print("\nExtracting CNN features...")

F_all = extract_features(X)

F_k002_cal = F_all[k002_cal_mask]
F_k003_cal = F_all[k003_cal_mask]
F_test = F_all[test_mask]

print("Feature extraction completed.")

print("Feature matrix:", F_all.shape)
print("Test feature matrix:", F_test.shape)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(
    F_fit,
    amount_name,
    actual_seconds,
    selected_recordings,
    seed,
):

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

    calibration_scores = np.concatenate([
        score(F_k002_cal),
        score(F_k003_cal),
    ])

    threshold = np.percentile(
        calibration_scores,
        PERCENTILE,
    )

    test_scores = score(F_test)

    predictions = (
        test_scores > threshold
    ).astype(int)

    healthy = y_test == 0

    result = {
        "seed": seed,
        "reference_amount": amount_name,
        "target_seconds": DURATIONS[amount_name],
        "actual_reference_seconds": actual_seconds,
        "reference_recordings": selected_recordings,
        "reference_windows": len(F_fit),
        "threshold": threshold,
        "calibration_FAR": np.mean(
            calibration_scores > threshold
        ),
        "healthy_FAR": np.mean(
            predictions[healthy] == 1
        ),
        "fault_recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test,
            predictions,
        ),
        "ROC_AUC": roc_auc_score(
            y_test,
            test_scores,
        ),
    }

    return result


# ============================================================
# RUN EXPERIMENT FOR 10 RANDOM SEEDS
# ============================================================

all_results = []

for seed in SEEDS:

    print("\n")
    print("#" * 75)
    print("RANDOM SEED:", seed)
    print("#" * 75)

    # Create one shuffled recording order for this seed.
    # All four durations use nested selections from this order.

    shuffled_recordings = recording_info.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)

    for amount_name, target_seconds in DURATIONS.items():

        print("\n" + "=" * 65)
        print("REFERENCE AMOUNT:", amount_name)
        print("SEED:", seed)
        print("=" * 65)

        selected_ids = []
        accumulated_seconds = 0.0

        for _, row in shuffled_recordings.iterrows():

            if accumulated_seconds >= target_seconds:
                break

            selected_ids.append(row.recording_id)
            accumulated_seconds += row.duration

        if accumulated_seconds < target_seconds:
            raise ValueError(
                f"Insufficient reference data for {amount_name}, "
                f"seed {seed}"
            )

        selected_mask = fit_meta["recording_id"].isin(
            selected_ids
        )

        selected_indices = (
            fit_meta.index[selected_mask].to_numpy()
        )

        F_fit = F_all[selected_indices]

        result = evaluate(
            F_fit=F_fit,
            amount_name=amount_name,
            actual_seconds=accumulated_seconds,
            selected_recordings=len(selected_ids),
            seed=seed,
        )

        all_results.append(result)

        print("Selected recordings:", len(selected_ids))
        print("Actual duration:", round(accumulated_seconds, 2))
        print("Reference windows:", len(F_fit))
        print("Threshold:", round(result["threshold"], 4))
        print("Calibration FAR:", round(result["calibration_FAR"], 4))
        print("Healthy FAR:", round(result["healthy_FAR"], 4))
        print("Fault recall:", round(result["fault_recall"], 4))
        print("Balanced accuracy:", round(result["balanced_accuracy"], 4))
        print("ROC AUC:", round(result["ROC_AUC"], 4))


# ============================================================
# SAVE INDIVIDUAL RUN RESULTS
# ============================================================

runs_df = pd.DataFrame(all_results)

runs_file = RESULTS_DIR / "healthy_data_amount_runs.csv"

runs_df.to_csv(runs_file, index=False)

print("\nSaved individual runs:", runs_file)


# ============================================================
# CALCULATE MEAN AND STANDARD DEVIATION
# ============================================================

metrics = [
    "actual_reference_seconds",
    "reference_recordings",
    "reference_windows",
    "threshold",
    "calibration_FAR",
    "healthy_FAR",
    "fault_recall",
    "accuracy",
    "balanced_accuracy",
    "ROC_AUC",
]

summary_df = (
    runs_df.groupby(
        ["reference_amount", "target_seconds"],
        sort=False,
    )[metrics]
    .agg(["mean", "std"])
    .reset_index()
)

summary_file = RESULTS_DIR / "healthy_data_amount_summary.csv"

summary_df.to_csv(summary_file, index=False)

print("\n" + "=" * 85)
print("HEALTHY DATA AMOUNT EXPERIMENT: MEAN AND STANDARD DEVIATION")
print("=" * 85)

for amount_name in DURATIONS:

    row = summary_df[
        summary_df["reference_amount"] == amount_name
    ].iloc[0]

    print("\nREFERENCE AMOUNT:", amount_name)

    for metric in [
        "actual_reference_seconds",
        "threshold",
        "healthy_FAR",
        "fault_recall",
        "balanced_accuracy",
        "ROC_AUC",
    ]:

        mean_value = row[(metric, "mean")]
        std_value = row[(metric, "std")]

        print(
            f"{metric:28s}: "
            f"{mean_value:.4f} +/- {std_value:.4f}"
        )

print("\nSaved summary:", summary_file)


# ============================================================
# PREPARE DATA FOR PLOTS
# ============================================================

plot_df = (
    runs_df.groupby("target_seconds")
    .agg(
        healthy_FAR_mean=("healthy_FAR", "mean"),
        healthy_FAR_std=("healthy_FAR", "std"),

        fault_recall_mean=("fault_recall", "mean"),
        fault_recall_std=("fault_recall", "std"),

        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
    )
    .reset_index()
)


# ============================================================
# PLOT 1: FAULT RECALL AND BALANCED ACCURACY
# ============================================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    plot_df["target_seconds"],
    plot_df["fault_recall_mean"],
    yerr=plot_df["fault_recall_std"],
    marker="o",
    capsize=5,
    linewidth=2,
    label="Fault recall",
)

plt.errorbar(
    plot_df["target_seconds"],
    plot_df["balanced_accuracy_mean"],
    yerr=plot_df["balanced_accuracy_std"],
    marker="s",
    capsize=5,
    linewidth=2,
    label="Balanced accuracy",
)

plt.xlabel("Healthy reference duration (seconds)")
plt.ylabel("Performance")
plt.title("Detection Performance vs Healthy Reference Duration")

plt.xticks(
    list(DURATIONS.values()),
    ["10 s", "30 s", "60 s", "120 s"],
)

plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

performance_plot = (
    FIGURES_DIR / "09_healthy_data_amount_detection.png"
)

plt.savefig(performance_plot, dpi=300)
plt.close()


# ============================================================
# PLOT 2: HEALTHY FALSE ALARM RATE
# ============================================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    plot_df["target_seconds"],
    plot_df["healthy_FAR_mean"],
    yerr=plot_df["healthy_FAR_std"],
    marker="o",
    capsize=5,
    linewidth=2,
)

plt.xlabel("Healthy reference duration (seconds)")
plt.ylabel("Healthy false alarm rate")
plt.title("Healthy False Alarm Rate vs Reference Duration")

plt.xticks(
    list(DURATIONS.values()),
    ["10 s", "30 s", "60 s", "120 s"],
)

plt.ylim(bottom=0)
plt.grid(True, alpha=0.3)
plt.tight_layout()

far_plot = (
    FIGURES_DIR / "10_healthy_data_amount_false_alarm.png"
)

plt.savefig(far_plot, dpi=300)
plt.close()


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT COMPLETED")
print("=" * 75)

print("Random seeds:", len(SEEDS))
print("Runs per duration:", len(SEEDS))
print("Total evaluations:", len(runs_df))

print("\nGenerated files:")
print(runs_file)
print(summary_file)
print(performance_plot)
print(far_plot)
