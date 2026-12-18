
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT
    / "data"
    / "paderborn"
    / "processed"
    / "unseen_bearing_evaluation"
)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"

SPLIT_FILE = ROOT / "results" / "n09_self_adapted_splits.csv"

MODEL_FILE = ROOT / "data" / "models" / "cwru_source_model.pth"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDITION = "N09_M07_F10"

THRESHOLD_PERCENTILE = 99
BATCH_SIZE = 256

DEVICE = torch.device("cpu")


# ============================================================
# 2. CNN ARCHITECTURE
# ============================================================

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

        features = self.features(x)

        return self.classifier(features)


# ============================================================
# 3. LOAD FROZEN CWRU MODEL
# ============================================================

def load_source_model():

    print("\nLoading original CWRU CNN...")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    model = BearingCNN().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # Explicitly freeze all CNN parameters.
    for parameter in model.parameters():
        parameter.requires_grad = False

    print("Original CWRU CNN loaded successfully.")

    return model


# ============================================================
# 4. EXTRACT 64-DIMENSIONAL CNN FEATURES
# ============================================================

def extract_features(model, signals):

    print("\nExtracting CNN features...")

    all_features = []

    with torch.no_grad():

        for start in range(0, len(signals), BATCH_SIZE):

            end = min(
                start + BATCH_SIZE,
                len(signals)
            )

            batch = torch.from_numpy(
                signals[start:end]
            ).float()

            batch = batch.unsqueeze(1).to(DEVICE)

            features = model.features(batch)

            features = features.flatten(start_dim=1)

            all_features.append(
                features.cpu().numpy()
            )

    features = np.concatenate(
        all_features,
        axis=0
    )

    print("Feature extraction completed.")
    print("Feature shape:", features.shape)

    return features


# ============================================================
# 5. CALCULATE METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, scores):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    healthy_far = (
        fp / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    fault_recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else np.nan
    )

    try:

        auc = roc_auc_score(
            y_true,
            scores
        )

    except ValueError:

        auc = np.nan

    return {

        "window_count": len(y_true),

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "healthy_recall": recall_score(
            y_true,
            y_pred,
            pos_label=0,
            zero_division=0
        ),

        "fault_recall": recall_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "roc_auc": auc,

        "healthy_far": healthy_far,

        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }


# ============================================================
# 6. LOAD DATA AND VALIDATE SPLIT
# ============================================================

def main():

    print("Evaluation device:", DEVICE)

    print("\nLoading Paderborn evaluation data...")

    data = np.load(DATA_FILE)

    X_signal = data["X_signal"].astype(np.float32)

    metadata = pd.read_csv(METADATA_FILE)

    assignments = pd.read_csv(SPLIT_FILE)

    print("Signal shape:", X_signal.shape)
    print("Metadata rows:", len(metadata))
    print("Split assignment rows:", len(assignments))

    if len(X_signal) != len(metadata):

        raise ValueError(
            "Signal and metadata row counts do not match."
        )

    required_metadata = {
        "window_id",
        "recording_id",
        "condition",
        "label",
        "start_time_s",
        "end_time_s"
    }

    required_assignments = {
        "recording_id",
        "condition",
        "label",
        "role"
    }

    if not required_metadata.issubset(metadata.columns):

        raise ValueError("Required metadata columns are missing.")

    if not required_assignments.issubset(assignments.columns):

        raise ValueError("Required split columns are missing.")

    if assignments["recording_id"].duplicated().any():

        raise ValueError("Duplicate recording assignments found.")

    if metadata["window_id"].duplicated().any():

        raise ValueError("Duplicate window IDs found.")

    # --------------------------------------------------------
    # Check expected recording roles
    # --------------------------------------------------------

    print("\nN09 recording assignments:")

    print(
        assignments.groupby(
            ["condition", "role"]
        )["recording_id"]
        .nunique()
        .to_string()
    )

    expected_counts = {
        ("K002", "healthy_reference_fit"): 10,
        ("K002", "healthy_final_test"): 9,
        ("K003", "healthy_threshold_calibration"): 5,
        ("K003", "healthy_final_test"): 14,
        ("KA03", "fault_final_test"): 20,
        ("KI03", "fault_final_test"): 19,
    }

    actual_counts = (
        assignments.groupby(
            ["condition", "role"]
        )["recording_id"]
        .nunique()
        .to_dict()
    )

    for key, expected in expected_counts.items():

        actual = actual_counts.get(key, 0)

        if actual != expected:

            raise ValueError(
                f"Unexpected split count for {key}: "
                f"expected {expected}, got {actual}"
            )

    # --------------------------------------------------------
    # Check that roles do not overlap
    # --------------------------------------------------------

    role_sets = {
        role: set(
            assignments.loc[
                assignments["role"] == role,
                "recording_id"
            ]
        )
        for role in assignments["role"].unique()
    }

    role_names = list(role_sets.keys())

    for i in range(len(role_names)):

        for j in range(i + 1, len(role_names)):

            overlap = (
                role_sets[role_names[i]]
                & role_sets[role_names[j]]
            )

            if overlap:

                raise ValueError(
                    "Recording leakage detected between "
                    f"{role_names[i]} and {role_names[j]}"
                )

    # --------------------------------------------------------
    # Filter N09 metadata and preserve original row positions
    # --------------------------------------------------------

    metadata = metadata.copy()

    metadata["_row_index"] = np.arange(len(metadata))

    n09_metadata = metadata[
        metadata["window_id"].str.startswith(
            CONDITION + "_"
        )
    ].copy()

    if n09_metadata.empty:

        raise ValueError("No N09 windows found.")

    # Only the recordings in the new N09 split are included.
    current_metadata = n09_metadata.merge(
        assignments[
            ["recording_id", "condition", "label", "role"]
        ],
        on=["recording_id", "condition", "label"],
        how="inner",
        validate="many_to_one",
        suffixes=("", "_assignment")
    )

    current_metadata = current_metadata.sort_values(
        "_row_index"
    ).reset_index(drop=True)

    if current_metadata["recording_id"].nunique() != 77:

        raise ValueError(
            "Expected exactly 77 assigned N09 recordings."
        )

    row_indices = current_metadata[
        "_row_index"
    ].to_numpy(dtype=int)

    X_n09 = X_signal[row_indices]

    print("\nN09 windows:", len(X_n09))
    print(
        "N09 recordings:",
        current_metadata["recording_id"].nunique()
    )

    # Confirm the labels match the bearing groups.
    expected_labels = {
        "K002": 0,
        "K003": 0,
        "KA03": 1,
        "KI03": 1
    }

    for bearing, expected_label in expected_labels.items():

        observed = current_metadata.loc[
            current_metadata["condition"] == bearing,
            "label"
        ].unique()

        if len(observed) != 1 or observed[0] != expected_label:

            raise ValueError(
                f"Unexpected label for {bearing}: {observed}"
            )


    # ========================================================
    # 7. LOAD MODEL AND EXTRACT FEATURES
    # ========================================================

    model = load_source_model()

    features = extract_features(
        model,
        X_n09
    )

    if features.shape != (len(current_metadata), 64):

        raise ValueError(
            "Unexpected CNN feature dimensions."
        )


    # ========================================================
    # 8. FIT HEALTHY N09 REFERENCE
    # ========================================================

    print("\n")
    print("=" * 65)
    print("N09 SELF-ADAPTED HEALTHY REFERENCE")
    print("=" * 65)

    fit_mask = (
        (current_metadata["role"] == "healthy_reference_fit")
        & (current_metadata["condition"] == "K002")
        & (current_metadata["label"] == 0)
    ).to_numpy()

    X_fit = features[fit_mask]

    fit_metadata = current_metadata.loc[
        fit_mask
    ].copy()

    if len(X_fit) == 0:

        raise ValueError("No healthy reference fitting windows.")

    print("\nReference recordings:",
          fit_metadata["recording_id"].nunique())

    print("Reference windows:", len(X_fit))

    covariance_model = LedoitWolf()

    covariance_model.fit(X_fit)

    print("Healthy reference distribution fitted.")


    # ========================================================
    # 9. CALIBRATE THRESHOLD USING SEPARATE K003 RECORDINGS
    # ========================================================

    calibration_mask = (
        (current_metadata["role"] == "healthy_threshold_calibration")
        & (current_metadata["condition"] == "K003")
        & (current_metadata["label"] == 0)
    ).to_numpy()

    X_calibration = features[calibration_mask]

    calibration_metadata = current_metadata.loc[
        calibration_mask
    ].copy()

    if len(X_calibration) == 0:

        raise ValueError("No healthy calibration windows.")

    print("\nCalibration recordings:",
          calibration_metadata["recording_id"].nunique())

    print("Calibration windows:", len(X_calibration))

    calibration_scores = covariance_model.mahalanobis(
        X_calibration
    )

    threshold = float(
        np.percentile(
            calibration_scores,
            THRESHOLD_PERCENTILE
        )
    )

    calibration_far = float(
        np.mean(calibration_scores > threshold)
    )

    print("\nThreshold percentile:", THRESHOLD_PERCENTILE)
    print("N09 threshold:", threshold)
    print("Calibration FAR:", calibration_far)


    # ========================================================
    # 10. FINAL TEST
    # ========================================================

    test_mask = current_metadata["role"].isin([
        "healthy_final_test",
        "fault_final_test"
    ]).to_numpy()

    X_test = features[test_mask]

    test_metadata = current_metadata.loc[
        test_mask
    ].copy().reset_index(drop=True)

    if len(X_test) == 0:

        raise ValueError("No final test windows found.")

    print("\nFinal test recordings:",
          test_metadata["recording_id"].nunique())

    print("Final test windows:", len(X_test))

    test_scores = covariance_model.mahalanobis(
        X_test
    )

    y_true = test_metadata["label"].to_numpy(dtype=int)

    y_pred = (
        test_scores > threshold
    ).astype(int)


    # ========================================================
    # 11. WINDOW-LEVEL RESULTS
    # ========================================================

    window_metrics = calculate_metrics(
        y_true,
        y_pred,
        test_scores
    )

    print("\nWINDOW-LEVEL RESULTS")
    print("=" * 65)

    for key, value in window_metrics.items():

        print(f"{key}: {value}")

    print("\nWindow confusion matrix:")

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )
    )


    # ========================================================
    # 12. RECORDING-LEVEL RESULTS
    # ========================================================

    window_output = test_metadata[
        [
            "window_id",
            "recording_id",
            "condition",
            "label",
            "role",
            "start_time_s",
            "end_time_s"
        ]
    ].copy()

    window_output["anomaly_score"] = test_scores
    window_output["threshold"] = threshold
    window_output["predicted_label"] = y_pred

    window_output["correct"] = (
        window_output["label"]
        == window_output["predicted_label"]
    )

    recording_results = (
        window_output.groupby("recording_id")
        .agg(
            condition=("condition", "first"),
            role=("role", "first"),
            true_label=("label", "first"),
            window_count=("label", "size"),
            mean_anomaly_score=("anomaly_score", "mean"),
            median_anomaly_score=("anomaly_score", "median"),
            alarm_fraction=("predicted_label", "mean"),
            correct_window_fraction=("correct", "mean")
        )
        .reset_index()
    )

    # More than 50% of windows must exceed the threshold
    # for the recording to be classified as faulty.

    recording_results["predicted_label"] = (
        recording_results["alarm_fraction"] > 0.50
    ).astype(int)

    recording_metrics = calculate_metrics(
        recording_results["true_label"].to_numpy(),
        recording_results["predicted_label"].to_numpy(),
        recording_results["mean_anomaly_score"].to_numpy()
    )

    print("\nRECORDING-LEVEL RESULTS")
    print("=" * 65)

    for key, value in recording_metrics.items():

        print(f"{key}: {value}")

    print("\nRecording confusion matrix:")

    print(
        confusion_matrix(
            recording_results["true_label"],
            recording_results["predicted_label"],
            labels=[0, 1]
        )
    )


    # ========================================================
    # 13. RESULTS BY BEARING GROUP
    # ========================================================

    print("\nRESULTS BY BEARING GROUP")
    print("=" * 65)

    group_results = []

    for bearing, frame in window_output.groupby("condition"):

        group_results.append({

            "bearing_group": bearing,

            "label": int(frame["label"].iloc[0]),

            "recordings": frame["recording_id"].nunique(),

            "windows": len(frame),

            "window_accuracy": accuracy_score(
                frame["label"],
                frame["predicted_label"]
            ),

            "fault_alarm_fraction": float(
                frame["predicted_label"].mean()
            ),

            "mean_anomaly_score": float(
                frame["anomaly_score"].mean()
            ),

            "median_anomaly_score": float(
                frame["anomaly_score"].median()
            )
        })

    group_results_df = pd.DataFrame(group_results)

    print(group_results_df.to_string(index=False))


    # ========================================================
    # 14. SAVE ALL RESULTS
    # ========================================================

    summary_row = {

        "operating_condition": CONDITION,

        "reference_recordings": fit_metadata[
            "recording_id"
        ].nunique(),

        "reference_windows": len(X_fit),

        "calibration_recordings": calibration_metadata[
            "recording_id"
        ].nunique(),

        "calibration_windows": len(X_calibration),

        "test_recordings": test_metadata[
            "recording_id"
        ].nunique(),

        "test_windows": len(X_test),

        "threshold_percentile": THRESHOLD_PERCENTILE,

        "threshold": threshold,

        "calibration_far": calibration_far,

        **{
            f"window_{key}": value
            for key, value in window_metrics.items()
        },

        **{
            f"recording_{key}": value
            for key, value in recording_metrics.items()
        }
    }

    summary_df = pd.DataFrame([summary_row])

    summary_file = (
        RESULTS_DIR / "n09_self_adapted_summary.csv"
    )

    window_file = (
        RESULTS_DIR / "n09_self_adapted_window_results.csv"
    )

    recording_file = (
        RESULTS_DIR / "n09_self_adapted_recording_results.csv"
    )

    group_file = (
        RESULTS_DIR / "n09_self_adapted_group_results.csv"
    )

    summary_df.to_csv(summary_file, index=False)
    window_output.to_csv(window_file, index=False)
    recording_results.to_csv(recording_file, index=False)
    group_results_df.to_csv(group_file, index=False)

    print("\n")
    print("=" * 65)
    print("N09 SELF-ADAPTED EVALUATION SUMMARY")
    print("=" * 65)

    print(
        summary_df[
            [
                "operating_condition",
                "reference_recordings",
                "calibration_recordings",
                "test_recordings",
                "threshold",
                "window_accuracy",
                "window_balanced_accuracy",
                "window_healthy_far",
                "window_fault_recall",
                "window_roc_auc",
                "recording_accuracy",
                "recording_balanced_accuracy",
                "recording_fault_recall"
            ]
        ].to_string(index=False)
    )

    print("\nSaved files:")

    print(summary_file)
    print(window_file)
    print(recording_file)
    print(group_file)

    print("\nN09 self-adapted evaluation completed successfully.")


# ============================================================
# 15. RUN
# ============================================================

if __name__ == "__main__":

    main()
