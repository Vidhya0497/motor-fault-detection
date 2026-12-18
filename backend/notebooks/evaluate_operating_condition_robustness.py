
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

DATA_FILE = (
    ROOT
    / "data"
    / "paderborn"
    / "processed"
    / "unseen_bearing_evaluation"
    / "unseen_bearing_windows.npz"
)

METADATA_FILE = (
    ROOT
    / "data"
    / "paderborn"
    / "processed"
    / "unseen_bearing_evaluation"
    / "unseen_bearing_metadata.csv"
)

ASSIGNMENT_FILE = ROOT / "results" / "operating_condition_splits.csv"

MODEL_FILE = ROOT / "models" / "cwru_source_model.pth"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD_PERCENTILE = 99
BATCH_SIZE = 256

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. CNN ARCHITECTURE
# ============================================================

class BearingCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                in_channels=1,
                out_channels=16,
                kernel_size=7,
                padding=3
            ),

            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(
                in_channels=16,
                out_channels=32,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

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

        output = self.classifier(features)

        return output


# ============================================================
# 3. LOAD TRAINED CWRU MODEL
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

    print("Original CWRU CNN loaded successfully.")

    return model


# ============================================================
# 4. EXTRACT CNN FEATURES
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
# 5. CALCULATE EVALUATION METRICS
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

        "fault_recall": recall_score(
            y_true,
            y_pred,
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
# 6. LOAD DATA AND METADATA
# ============================================================

def main():

    print("Evaluation device:", DEVICE)

    print("\nLoading Paderborn evaluation data...")

    data = np.load(DATA_FILE)

    X_signal = data["X_signal"].astype(
        np.float32
    )

    metadata = pd.read_csv(
        METADATA_FILE
    )

    assignments = pd.read_csv(
        ASSIGNMENT_FILE
    )

    print("Signal shape:", X_signal.shape)
    print("Metadata rows:", len(metadata))
    print("Assignment rows:", len(assignments))

    if len(X_signal) != len(metadata):

        raise ValueError(
            "Signal and metadata row counts do not match."
        )

    required_assignment_columns = {
        "recording_id",
        "heldout_condition",
        "role"
    }

    missing = (
        required_assignment_columns
        - set(assignments.columns)
    )

    if missing:

        raise ValueError(
            f"Missing assignment columns: {missing}"
        )

    # Preserve original metadata row positions.
    metadata = metadata.copy()

    metadata["_row_index"] = np.arange(
        len(metadata)
    )

    # --------------------------------------------------------
    # Check recording assignments
    # --------------------------------------------------------

    duplicate_count = assignments.duplicated(
        ["heldout_condition", "recording_id"]
    ).sum()

    if duplicate_count > 0:

        raise ValueError(
            "Duplicate recording assignments exist "
            "within a held-out evaluation condition."
        )

    heldout_conditions = sorted(
        assignments["heldout_condition"].dropna().unique()
    )

    print("\nHeld-out operating conditions:")

    for condition in heldout_conditions:

        count = (
            assignments[
                assignments["heldout_condition"] == condition
            ]["recording_id"].nunique()
        )

        print(f"{condition}: {count} recordings")

    # ========================================================
    # 7. LOAD MODEL AND EXTRACT FEATURES
    # ========================================================

    model = load_source_model()

    features = extract_features(
        model,
        X_signal
    )

    if len(features) != len(metadata):

        raise ValueError(
            "Feature and metadata row counts do not match."
        )

    # ========================================================
    # 8. EVALUATE EACH HELD-OUT CONDITION
    # ========================================================

    window_results = []
    recording_results = []
    summary_results = []

    for heldout_condition in heldout_conditions:

        print("\n")
        print("=" * 65)
        print("HELD-OUT CONDITION:", heldout_condition)
        print("=" * 65)

        # IMPORTANT:
        # Filter using heldout_condition, NOT operating_condition.

        current_assignment = assignments[
            assignments["heldout_condition"]
            == heldout_condition
        ][
            ["recording_id", "role"]
        ].copy()

        # Every recording must have exactly one role
        # within this evaluation.

        if current_assignment["recording_id"].duplicated().any():

            raise ValueError(
                f"Duplicate recording assignments for "
                f"{heldout_condition}"
            )

        # Attach the assignment to the original metadata.
        # Keep original row positions to align CNN features.

        current_metadata = metadata.merge(
            current_assignment,
            on="recording_id",
            how="inner",
            validate="many_to_one"
        )

        current_metadata = current_metadata.sort_values(
            "_row_index"
        ).reset_index(drop=True)

        row_indices = current_metadata[
            "_row_index"
        ].to_numpy(dtype=int)

        current_features = features[
            row_indices
        ]

        # ----------------------------------------------------
        # Show assignment counts
        # ----------------------------------------------------

        print("\nRecording role counts:")

        print(
            current_assignment["role"]
            .value_counts()
            .to_string()
        )

        # ----------------------------------------------------
        # FIT: healthy K002 reference recordings
        # ----------------------------------------------------

        fit_mask = (

            (current_metadata["role"].to_numpy()
             == "healthy_reference_fit")

            &

            (current_metadata["condition"].to_numpy()
             == "K002")

            &

            (current_metadata["label"].to_numpy()
             == 0)
        )

        X_fit = current_features[
            fit_mask
        ]

        if len(X_fit) == 0:

            raise ValueError(
                f"No healthy fitting data for {heldout_condition}"
            )

        print(
            "\nHealthy reference fitting windows:",
            len(X_fit)
        )

        # ----------------------------------------------------
        # CALIBRATION: healthy K002 and K003
        # ----------------------------------------------------

        calibration_mask = (

            (current_metadata["role"].to_numpy()
             == "healthy_threshold_calibration")

            &

            (current_metadata["label"].to_numpy()
             == 0)
        )

        X_calibration = current_features[
            calibration_mask
        ]

        if len(X_calibration) == 0:

            raise ValueError(
                f"No calibration data for {heldout_condition}"
            )

        print(
            "Healthy calibration windows:",
            len(X_calibration)
        )

        # ----------------------------------------------------
        # FIT HEALTHY FEATURE DISTRIBUTION
        # ----------------------------------------------------

        print("\nFitting healthy reference distribution...")

        covariance_model = LedoitWolf()

        covariance_model.fit(
            X_fit
        )

        # ----------------------------------------------------
        # CALCULATE CALIBRATION ANOMALY SCORES
        # ----------------------------------------------------

        calibration_scores = covariance_model.mahalanobis(
            X_calibration
        )

        threshold = np.percentile(
            calibration_scores,
            THRESHOLD_PERCENTILE
        )

        calibration_far = np.mean(
            calibration_scores > threshold
        )

        print(
            "Threshold:",
            round(float(threshold), 4)
        )

        print(
            "Calibration FAR:",
            round(float(calibration_far), 4)
        )

        # ----------------------------------------------------
        # FINAL TEST: healthy and faulty recordings
        # ----------------------------------------------------

        test_mask = current_metadata[
            "role"
        ].isin([
            "healthy_final_test",
            "fault_final_test"
        ]).to_numpy()

        X_test = current_features[
            test_mask
        ]

        test_metadata = current_metadata.loc[
            test_mask
        ].copy().reset_index(drop=True)

        if len(X_test) == 0:

            raise ValueError(
                f"No final test data for {heldout_condition}"
            )

        print(
            "Final test windows:",
            len(X_test)
        )

        # ----------------------------------------------------
        # SCORE FINAL TEST WINDOWS
        # ----------------------------------------------------

        test_scores = covariance_model.mahalanobis(
            X_test
        )

        y_true = test_metadata[
            "label"
        ].to_numpy(dtype=int)

        y_pred = (
            test_scores > threshold
        ).astype(int)

        # ----------------------------------------------------
        # WINDOW-LEVEL METRICS
        # ----------------------------------------------------

        metrics = calculate_metrics(
            y_true,
            y_pred,
            test_scores
        )

        print("\nWINDOW-LEVEL RESULTS")

        for key, value in metrics.items():

            print(
                f"{key}: {value}"
            )

        summary_row = {

            "heldout_condition": heldout_condition,

            "fit_windows": len(X_fit),

            "calibration_windows": len(X_calibration),

            "test_windows": len(X_test),

            "threshold": float(threshold),

            "calibration_far": float(calibration_far),

            **metrics
        }

        summary_results.append(
            summary_row
        )

        # ----------------------------------------------------
        # SAVE WINDOW RESULTS
        # ----------------------------------------------------

        window_output = test_metadata[
            [
                "window_id",
                "recording_id",
                "condition",
                "label",
                "start_time_s",
                "end_time_s"
            ]
        ].copy()

        window_output["heldout_condition"] = (
            heldout_condition
        )

        window_output["anomaly_score"] = (
            test_scores
        )

        window_output["threshold"] = (
            threshold
        )

        window_output["predicted_label"] = (
            y_pred
        )

        window_results.append(
            window_output
        )

        # ----------------------------------------------------
        # RECORDING-LEVEL EVALUATION
        # ----------------------------------------------------

        recording_data = window_output.copy()

        recording_data["correct"] = (
            recording_data["label"]
            == recording_data["predicted_label"]
        )

        recording_summary = (
            recording_data.groupby(
                "recording_id"
            )
            .agg(

                condition=("condition", "first"),

                true_label=("label", "first"),

                window_count=("label", "size"),

                mean_anomaly_score=(
                    "anomaly_score",
                    "mean"
                ),

                alarm_fraction=(
                    "predicted_label",
                    "mean"
                ),

                correct_window_fraction=(
                    "correct",
                    "mean"
                )
            )
            .reset_index()
        )

        # Recording is flagged if more than 50% of its
        # windows exceed the anomaly threshold.

        recording_summary["predicted_label"] = (
            recording_summary["alarm_fraction"] > 0.50
        ).astype(int)

        recording_summary["heldout_condition"] = (
            heldout_condition
        )

        recording_results.append(
            recording_summary
        )

        recording_metrics = calculate_metrics(
            recording_summary["true_label"].to_numpy(),
            recording_summary["predicted_label"].to_numpy(),
            recording_summary["mean_anomaly_score"].to_numpy()
        )

        print("\nRECORDING-LEVEL RESULTS")

        for key, value in recording_metrics.items():

            print(
                f"{key}: {value}"
            )

        summary_results[-1].update({

            "recording_count": len(recording_summary),

            "recording_accuracy": recording_metrics[
                "accuracy"
            ],

            "recording_balanced_accuracy": (
                recording_metrics["balanced_accuracy"]
            ),

            "recording_healthy_far": (
                recording_metrics["healthy_far"]
            ),

            "recording_fault_recall": (
                recording_metrics["fault_recall"]
            )
        })

    # ========================================================
    # 9. SAVE ALL RESULTS
    # ========================================================

    print("\n")
    print("=" * 65)
    print("SAVING RESULTS")
    print("=" * 65)

    window_results_df = pd.concat(
        window_results,
        ignore_index=True
    )

    recording_results_df = pd.concat(
        recording_results,
        ignore_index=True
    )

    summary_results_df = pd.DataFrame(
        summary_results
    )

    window_file = (
        RESULTS_DIR
        / "operating_condition_window_results.csv"
    )

    recording_file = (
        RESULTS_DIR
        / "operating_condition_recording_results.csv"
    )

    summary_file = (
        RESULTS_DIR
        / "operating_condition_summary.csv"
    )

    window_results_df.to_csv(
        window_file,
        index=False
    )

    recording_results_df.to_csv(
        recording_file,
        index=False
    )

    summary_results_df.to_csv(
        summary_file,
        index=False
    )

    print("\nSaved files:")

    print(window_file)
    print(recording_file)
    print(summary_file)

    print("\nFINAL OPERATING-CONDITION SUMMARY")

    display_columns = [
        "heldout_condition",
        "fit_windows",
        "calibration_windows",
        "test_windows",
        "threshold",
        "accuracy",
        "balanced_accuracy",
        "healthy_far",
        "fault_recall",
        "roc_auc",
        "recording_accuracy",
        "recording_balanced_accuracy"
    ]

    print(
        summary_results_df[
            display_columns
        ].to_string(index=False)
    )

    print(
        "\nEvaluation completed successfully."
    )


# ============================================================
# 10. RUN
# ============================================================

if __name__ == "__main__":

    main()
