
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.covariance import LedoitWolf


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/paderborn/processed/unseen_bearing_evaluation/unseen_bearing_windows.npz"
METADATA_FILE = ROOT / "data/paderborn/processed/unseen_bearing_evaluation/unseen_bearing_metadata.csv"
ASSIGNMENT_FILE = ROOT / "results/operating_condition_splits.csv"
MODEL_FILE = ROOT / "models/cwru_source_model.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HELDOUT = "N09_M07_F10"
BATCH_SIZE = 256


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
        return self.classifier(self.features(x))


def extract_features(model, signals):

    output = []

    with torch.no_grad():

        for start in range(0, len(signals), BATCH_SIZE):

            batch = torch.from_numpy(
                signals[start:start + BATCH_SIZE]
            ).float().unsqueeze(1).to(DEVICE)

            features = model.features(batch)
            features = features.flatten(start_dim=1)

            output.append(features.cpu().numpy())

    return np.concatenate(output, axis=0)


def print_distribution(title, scores):

    print("\n" + title)
    print("Windows:", len(scores))

    if len(scores) == 0:
        print("No scores found.")
        return

    print(
        pd.Series(scores).quantile(
            [0, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
        ).round(3).to_string()
    )


def main():

    print("Device:", DEVICE)

    data = np.load(DATA_FILE)
    signals = data["X_signal"].astype(np.float32)

    metadata = pd.read_csv(METADATA_FILE)
    assignments = pd.read_csv(ASSIGNMENT_FILE)

    metadata = metadata.copy()
    metadata["_row_index"] = np.arange(len(metadata))

    current_assignment = assignments[
        assignments["heldout_condition"] == HELDOUT
    ][["recording_id", "role"]].copy()

    current = metadata.merge(
        current_assignment,
        on="recording_id",
        how="inner",
        validate="many_to_one"
    ).sort_values("_row_index").reset_index(drop=True)

    print("\nLoading CNN...")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    model = BearingCNN().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Extracting features...")

    features = extract_features(model, signals)

    indices = current["_row_index"].to_numpy(dtype=int)
    current_features = features[indices]

    # Healthy reference fitting data
    fit_mask = (
        (current["role"] == "healthy_reference_fit").to_numpy()
        & (current["condition"] == "K002").to_numpy()
        & (current["label"] == 0).to_numpy()
    )

    # Healthy threshold calibration data
    calibration_mask = (
        (current["role"] == "healthy_threshold_calibration").to_numpy()
        & (current["label"] == 0).to_numpy()
    )

    # Healthy final test data
    healthy_test_mask = (
        (current["role"] == "healthy_final_test").to_numpy()
        & (current["label"] == 0).to_numpy()
    )

    X_fit = current_features[fit_mask]

    covariance = LedoitWolf()
    covariance.fit(X_fit)

    calibration_scores = covariance.mahalanobis(
        current_features[calibration_mask]
    )

    calibration_metadata = current.loc[
        calibration_mask
    ].reset_index(drop=True)

    threshold = np.percentile(calibration_scores, 99)

    print("\n" + "=" * 60)
    print("N09_M07_F10 CALIBRATION DIAGNOSTIC")
    print("=" * 60)

    print("Fit windows:", len(X_fit))
    print("Calibration windows:", len(calibration_scores))
    print("99th percentile threshold:", round(float(threshold), 3))

    for bearing in ["K002", "K003"]:

        mask = (
            calibration_metadata["condition"] == bearing
        ).to_numpy()

        print_distribution(
            f"CALIBRATION - {bearing}",
            calibration_scores[mask]
        )

    print("\n" + "=" * 60)
    print("HEALTHY FINAL TEST COMPARISON")
    print("=" * 60)

    healthy_test_scores = covariance.mahalanobis(
        current_features[healthy_test_mask]
    )

    healthy_metadata = current.loc[
        healthy_test_mask
    ].reset_index(drop=True)

    for bearing in ["K002", "K003"]:

        mask = (
            healthy_metadata["condition"] == bearing
        ).to_numpy()

        print_distribution(
            f"HEALTHY TEST - {bearing}",
            healthy_test_scores[mask]
        )

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
