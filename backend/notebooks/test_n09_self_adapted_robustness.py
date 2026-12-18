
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

MODEL_FILE = ROOT / "data" / "models" / "cwru_source_model.pth"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDITION = "N09_M07_F10"

THRESHOLD_PERCENTILE = 99
BATCH_SIZE = 256

SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]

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
# 3. LOAD FROZEN SOURCE MODEL
# ============================================================

def load_source_model():

    print("\nLoading original CWRU CNN...")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    model = BearingCNN().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    print("Original CWRU CNN loaded successfully.")

    return model


# ============================================================
# 4. EXTRACT CNN FEATURES ONCE
# ============================================================

def extract_features(model, signals):

    print("\nExtracting N09 CNN features...")

    all_features = []

    with torch.no_grad():

        for start in range(0, len(signals), BATCH_SIZE):

            end = min(start + BATCH_SIZE, len(signals))

            batch = torch.from_numpy(
                signals[start:end]
            ).float()

            batch = batch.unsqueeze(1).to(DEVICE)

            features = model.features(batch)
            features = features.flatten(start_dim=1)

            all_features.append(features.cpu().numpy())

    features = np.concatenate(all_features, axis=0)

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

    try:
        auc = roc_auc_score(y_true, scores)
    except ValueError:
        auc = np.nan

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "healthy_recall": recall_score(
            y_true, y_pred, pos_label=0, zero_division=0
        ),

        "fault_recall": recall_score(
            y_true, y_pred, pos_label=1, zero_division=0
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
# 6. CREATE ONE RECORDING-LEVEL SPLIT
# ============================================================

def create_split(metadata, seed):

    rng = np.random.default_rng(seed)

    role_map = {}

    expected_counts = {
        "K002": 19,
        "K003": 19,
        "KA03": 20,
        "KI03": 19
    }

    for bearing, expected in expected_counts.items():

        recording_ids = sorted(
            metadata.loc[
                metadata["condition"] == bearing,
                "recording_id"
            ].unique().tolist()
        )

        if len(recording_ids) != expected:
            raise ValueError(
                f"{bearing}: expected {expected} recordings, "
                f"found {len(recording_ids)}."
            )

        shuffled = rng.permutation(recording_ids).tolist()

        if bearing == "K002":

            for recording_id in shuffled[:10]:
                role_map[recording_id] = "healthy_reference_fit"

            for recording_id in shuffled[10:]:
                role_map[recording_id] = "healthy_final_test"

        elif bearing == "K003":

            for recording_id in shuffled[:5]:
                role_map[recording_id] = "healthy_threshold_calibration"

            for recording_id in shuffled[5:]:
                role_map[recording_id] = "healthy_final_test"

        elif bearing in ["KA03", "KI03"]:

            for recording_id in shuffled:
                role_map[recording_id] = "fault_final_test"

    if len(role_map) != 77:
        raise ValueError(
            f"Expected 77 unique recordings, got {len(role_map)}."
        )

    assignment_rows = []

    for recording_id, role in role_map.items():

        recording_info = metadata.loc[
            metadata["recording_id"] == recording_id
        ].iloc[0]

        assignment_rows.append({
            "seed": seed,
            "recording_id": recording_id,
            "condition": recording_info["condition"],
            "label": int(recording_info["label"]),
            "role": role
        })

    assignments = pd.DataFrame(assignment_rows)

    if assignments["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording assignments detected.")

    return role_map, assignments


# ============================================================
# 7. EVALUATE ONE SPLIT
# ============================================================

def evaluate_split(features, metadata, seed):

    role_map, assignments = create_split(metadata, seed)

    current_metadata = metadata.copy()

    current_metadata["role"] = (
        current_metadata["recording_id"].map(role_map)
    )

    if current_metadata["role"].isna().any():
        raise ValueError("Some recordings have no assigned role.")

    # --------------------------------------------------------
    # Reference fitting: 10 K002 healthy recordings
    # --------------------------------------------------------

    fit_mask = (
        current_metadata["role"] == "healthy_reference_fit"
    ).to_numpy()

    X_fit = features[fit_mask]

    fit_metadata = current_metadata.loc[fit_mask]

    if len(X_fit) == 0:
        raise ValueError("No reference fitting windows.")

    covariance_model = LedoitWolf()
    covariance_model.fit(X_fit)

    # --------------------------------------------------------
    # Threshold calibration: 5 K003 healthy recordings
    # --------------------------------------------------------

    calibration_mask = (
        current_metadata["role"]
        == "healthy_threshold_calibration"
    ).to_numpy()

    X_calibration = features[calibration_mask]

    calibration_metadata = current_metadata.loc[
        calibration_mask
    ]

    if len(X_calibration) == 0:
        raise ValueError("No calibration windows.")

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

    # --------------------------------------------------------
    # Final test: remaining healthy + all faulty recordings
    # --------------------------------------------------------

    test_mask = current_metadata["role"].isin([
        "healthy_final_test",
        "fault_final_test"
    ]).to_numpy()

    X_test = features[test_mask]

    test_metadata = current_metadata.loc[
        test_mask
    ].copy().reset_index(drop=True)

    test_scores = covariance_model.mahalanobis(X_test)

    y_true = test_metadata["label"].to_numpy(dtype=int)

    y_pred = (test_scores > threshold).astype(int)

    window_metrics = calculate_metrics(
        y_true,
        y_pred,
        test_scores
    )

    # --------------------------------------------------------
    # Recording-level evaluation
    # --------------------------------------------------------

    recording_output = test_metadata[
        [
            "recording_id",
            "condition",
            "label",
            "role"
        ]
    ].copy()

    recording_output["seed"] = seed
    recording_output["anomaly_score"] = test_scores
    recording_output["predicted_label"] = y_pred

    recording_results = (
        recording_output.groupby("recording_id")
        .agg(
            seed=("seed", "first"),
            condition=("condition", "first"),
            role=("role", "first"),
            true_label=("label", "first"),
            window_count=("label", "size"),
            mean_anomaly_score=("anomaly_score", "mean"),
            median_anomaly_score=("anomaly_score", "median"),
            alarm_fraction=("predicted_label", "mean")
        )
        .reset_index()
    )

    # More than 50% of windows must alarm for a faulty
    # recording-level prediction.

    recording_results["predicted_label"] = (
        recording_results["alarm_fraction"] > 0.50
    ).astype(int)

    recording_metrics = calculate_metrics(
        recording_results["true_label"].to_numpy(),
        recording_results["predicted_label"].to_numpy(),
        recording_results["mean_anomaly_score"].to_numpy()
    )

    # --------------------------------------------------------
    # Collect run results
    # --------------------------------------------------------

    run_result = {
        "seed": seed,

        "reference_recordings":
            fit_metadata["recording_id"].nunique(),

        "reference_windows": len(X_fit),

        "calibration_recordings":
            calibration_metadata["recording_id"].nunique(),

        "calibration_windows": len(X_calibration),

        "test_healthy_recordings":
            test_metadata.loc[
                test_metadata["label"] == 0,
                "recording_id"
            ].nunique(),

        "test_fault_recordings":
            test_metadata.loc[
                test_metadata["label"] == 1,
                "recording_id"
            ].nunique(),

        "test_recordings":
            test_metadata["recording_id"].nunique(),

        "test_windows": len(X_test),

        "threshold": threshold,
        "calibration_far": calibration_far
    }

    run_result.update({
        f"window_{key}": value
        for key, value in window_metrics.items()
    })

    run_result.update({
        f"recording_{key}": value
        for key, value in recording_metrics.items()
    })

    recording_results["threshold"] = threshold

    return run_result, assignments, recording_results


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("Evaluation device:", DEVICE)

    print("\nLoading Paderborn evaluation data...")

    data = np.load(DATA_FILE)

    X_signal = data["X_signal"].astype(np.float32)

    metadata = pd.read_csv(METADATA_FILE)

    if len(X_signal) != len(metadata):
        raise ValueError(
            "Signal and metadata row counts do not match."
        )

    required_columns = {
        "window_id",
        "recording_id",
        "condition",
        "label"
    }

    if not required_columns.issubset(metadata.columns):
        raise ValueError("Required metadata columns are missing.")

    if metadata["window_id"].duplicated().any():
        raise ValueError("Duplicate window IDs detected.")

    metadata["_row_index"] = np.arange(len(metadata))

    n09_metadata = metadata[
        metadata["window_id"].str.startswith(CONDITION + "_")
    ].copy()

    n09_metadata = n09_metadata.sort_values(
        "_row_index"
    ).reset_index(drop=True)

    if n09_metadata["recording_id"].nunique() != 77:
        raise ValueError(
            "Expected exactly 77 N09 recordings."
        )

    expected_labels = {
        "K002": 0,
        "K003": 0,
        "KA03": 1,
        "KI03": 1
    }

    for bearing, expected_label in expected_labels.items():

        observed = n09_metadata.loc[
            n09_metadata["condition"] == bearing,
            "label"
        ].unique()

        if len(observed) != 1 or observed[0] != expected_label:
            raise ValueError(
                f"Unexpected label for {bearing}: {observed}"
            )

    row_indices = n09_metadata["_row_index"].to_numpy(dtype=int)

    X_n09 = X_signal[row_indices]

    print("\nN09 signal shape:", X_n09.shape)
    print(
        "N09 recording counts:\n",
        n09_metadata.groupby("condition")["recording_id"]
        .nunique().to_string()
    )

    # --------------------------------------------------------
    # Extract frozen CNN features once
    # --------------------------------------------------------

    model = load_source_model()

    features = extract_features(model, X_n09)

    if features.shape != (len(n09_metadata), 64):
        raise ValueError("Unexpected CNN feature dimensions.")

    # --------------------------------------------------------
    # Run 10 recording-level splits
    # --------------------------------------------------------

    all_runs = []
    all_assignments = []
    all_recording_results = []

    print("\n")
    print("=" * 70)
    print("N09 SELF-ADAPTED 10-SEED ROBUSTNESS EXPERIMENT")
    print("=" * 70)

    for seed in SEEDS:

        print("\n" + "-" * 60)
        print(f"Running seed: {seed}")
        print("-" * 60)

        run_result, assignments, recording_results = evaluate_split(
            features,
            n09_metadata,
            seed
        )

        all_runs.append(run_result)
        all_assignments.append(assignments)
        all_recording_results.append(recording_results)

        print("Threshold:", run_result["threshold"])
        print(
            "Window accuracy:",
            run_result["window_accuracy"]
        )
        print(
            "Window balanced accuracy:",
            run_result["window_balanced_accuracy"]
        )
        print(
            "Window healthy FAR:",
            run_result["window_healthy_far"]
        )
        print(
            "Window fault recall:",
            run_result["window_fault_recall"]
        )
        print(
            "Recording accuracy:",
            run_result["recording_accuracy"]
        )
        print(
            "Recording fault recall:",
            run_result["recording_fault_recall"]
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    runs_df = pd.DataFrame(all_runs)

    assignments_df = pd.concat(
        all_assignments,
        ignore_index=True
    )

    recording_results_df = pd.concat(
        all_recording_results,
        ignore_index=True
    )

    numeric_columns = runs_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    numeric_columns.remove("seed")

    summary_df = (
        runs_df[numeric_columns]
        .agg(["mean", "std", "min", "max"])
        .T
        .reset_index()
        .rename(columns={"index": "metric"})
    )

    summary_df["successful_runs"] = len(runs_df)

    runs_file = (
        RESULTS_DIR
        / "n09_self_adapted_robustness_runs.csv"
    )

    summary_file = (
        RESULTS_DIR
        / "n09_self_adapted_robustness_summary.csv"
    )

    assignments_file = (
        RESULTS_DIR
        / "n09_self_adapted_robustness_assignments.csv"
    )

    recording_file = (
        RESULTS_DIR
        / "n09_self_adapted_robustness_recording_results.csv"
    )

    runs_df.to_csv(runs_file, index=False)
    summary_df.to_csv(summary_file, index=False)
    assignments_df.to_csv(assignments_file, index=False)
    recording_results_df.to_csv(recording_file, index=False)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("N09 SELF-ADAPTED ROBUSTNESS SUMMARY")
    print("=" * 70)

    display_metrics = [
        "threshold",
        "calibration_far",
        "window_accuracy",
        "window_balanced_accuracy",
        "window_healthy_far",
        "window_fault_recall",
        "window_roc_auc",
        "recording_accuracy",
        "recording_balanced_accuracy",
        "recording_healthy_far",
        "recording_fault_recall"
    ]

    print(
        runs_df[["seed"] + display_metrics].to_string(
            index=False
        )
    )

    print("\nMEAN AND STANDARD DEVIATION")

    important_metrics = [
        "threshold",
        "calibration_far",
        "window_accuracy",
        "window_balanced_accuracy",
        "window_healthy_far",
        "window_fault_recall",
        "window_roc_auc",
        "recording_accuracy",
        "recording_balanced_accuracy",
        "recording_healthy_far",
        "recording_fault_recall"
    ]

    print(
        runs_df[important_metrics]
        .agg(["mean", "std"])
        .to_string()
    )

    print("\nSaved files:")
    print(runs_file)
    print(summary_file)
    print(assignments_file)
    print(recording_file)

    print("\nN09 10-seed robustness experiment completed.")


# ============================================================
# 9. RUN
# ============================================================

if __name__ == "__main__":
    main()
