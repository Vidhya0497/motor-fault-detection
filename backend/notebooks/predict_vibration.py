
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scipy.signal import resample_poly
from sklearn.metrics import confusion_matrix


PROJECT = Path(__file__).resolve().parents[1]

BUNDLE_PATH = (
    PROJECT / "data" / "models"
    / "paderborn_deployment_bundle.pth"
)

DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# CNN ARCHITECTURE
# ---------------------------------------------------------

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
        x = self.classifier(x)

        return x


# ---------------------------------------------------------
# LOAD DEPLOYMENT BUNDLE
# ---------------------------------------------------------

def load_detector(bundle_path=BUNDLE_PATH):

    print("Loading deployment bundle...")

    bundle = torch.load(
        bundle_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = BearingCNN().to(DEVICE)

    model.load_state_dict(
        bundle["model_state_dict"]
    )

    model.eval()

    mean = bundle["healthy_mean"].cpu().numpy()
    precision = bundle["precision"].cpu().numpy()

    detector = {
        "model": model,
        "healthy_mean": mean,
        "precision": precision,
        "threshold": float(bundle["threshold"]),
        "sampling_rate": int(bundle["sampling_rate"]),
        "window_size": int(bundle["window_size"]),
        "window_step": int(bundle["window_step"]),
        "feature_dimensions": int(bundle["feature_dimensions"])
    }

    print("Detector loaded successfully.")
    print("Threshold:", detector["threshold"])

    return detector


# ---------------------------------------------------------
# RESAMPLE SIGNAL
# ---------------------------------------------------------

def resample_signal(signal, original_sampling_rate, target_sampling_rate):

    if original_sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    if original_sampling_rate == target_sampling_rate:
        return signal.astype(np.float64)

    from math import gcd

    divisor = gcd(
        int(original_sampling_rate),
        int(target_sampling_rate)
    )

    up = target_sampling_rate // divisor
    down = original_sampling_rate // divisor

    resampled = resample_poly(
        signal,
        up,
        down
    )

    return resampled.astype(np.float64)


# ---------------------------------------------------------
# CREATE WINDOWS
# ---------------------------------------------------------

def create_windows(signal, window_size, step):

    if len(signal) < window_size:
        raise ValueError(
            f"Signal too short. Need at least "
            f"{window_size} samples; received {len(signal)}."
        )

    windows = []

    for start in range(
        0,
        len(signal) - window_size + 1,
        step
    ):

        window = signal[
            start:start + window_size
        ]

        windows.append(window)

    return np.asarray(windows, dtype=np.float32)


# ---------------------------------------------------------
# NORMALIZE WINDOWS
# ---------------------------------------------------------

def normalize_windows(windows):

    normalized = []

    for window in windows:

        std = np.std(window)

        if std < 1e-8:
            raise ValueError(
                "A window has near-zero standard deviation."
            )

        normalized_window = (
            window - np.mean(window)
        ) / std

        normalized.append(normalized_window)

    return np.asarray(
        normalized,
        dtype=np.float32
    )


# ---------------------------------------------------------
# EXTRACT CNN FEATURES
# ---------------------------------------------------------

def extract_features(model, windows, batch_size=128):

    all_features = []

    with torch.no_grad():

        for start in range(
            0,
            len(windows),
            batch_size
        ):

            batch = windows[
                start:start + batch_size
            ]

            batch_tensor = torch.tensor(
                batch,
                dtype=torch.float32
            ).unsqueeze(1).to(DEVICE)

            features = model.features(
                batch_tensor
            ).flatten(start_dim=1)

            all_features.append(
                features.cpu().numpy()
            )

    return np.concatenate(
        all_features,
        axis=0
    )


# ---------------------------------------------------------
# CALCULATE ANOMALY SCORES
# ---------------------------------------------------------

def calculate_anomaly_scores(
    features,
    healthy_mean,
    precision
):

    differences = features - healthy_mean

    scores = np.einsum(
        "bi,ij,bj->b",
        differences,
        precision,
        differences
    )

    return scores


# ---------------------------------------------------------
# MAIN PREDICTION FUNCTION
# ---------------------------------------------------------

def predict_vibration(
    signal,
    original_sampling_rate,
    detector=None
):

    if detector is None:
        detector = load_detector()

    signal = np.asarray(
        signal,
        dtype=np.float64
    ).flatten()

    if signal.size == 0:
        raise ValueError("Input vibration signal is empty.")

    if not np.isfinite(signal).all():
        raise ValueError(
            "Input signal contains NaN or infinite values."
        )

    print("\nProcessing vibration signal...")

    print(
        "Original sampling rate:",
        original_sampling_rate
    )

    # Resample
    signal = resample_signal(
        signal,
        original_sampling_rate,
        detector["sampling_rate"]
    )

    print(
        "Resampled signal length:",
        len(signal)
    )

    # Create windows
    windows = create_windows(
        signal,
        detector["window_size"],
        detector["window_step"]
    )

    print("Number of windows:", len(windows))

    # Normalize
    windows = normalize_windows(windows)

    # CNN features
    features = extract_features(
        detector["model"],
        windows
    )

    if features.shape[1] != detector["feature_dimensions"]:
        raise ValueError(
            "Unexpected CNN feature dimension."
        )

    # Anomaly scores
    scores = calculate_anomaly_scores(
        features,
        detector["healthy_mean"],
        detector["precision"]
    )

    threshold = detector["threshold"]

    window_predictions = (
        scores > threshold
    ).astype(int)

    faulty_fraction = float(
        np.mean(window_predictions)
    )

    # Same recording-level rule used in prior experiments
    recording_prediction = int(
        faulty_fraction > 0.50
    )

    if recording_prediction == 1:
        status = "POTENTIAL FAULT"
    else:
        status = "HEALTHY"

    result = {
        "status": status,
        "predicted_label": recording_prediction,
        "threshold": threshold,
        "number_of_windows": len(windows),
        "mean_anomaly_score": float(np.mean(scores)),
        "median_anomaly_score": float(np.median(scores)),
        "minimum_anomaly_score": float(np.min(scores)),
        "maximum_anomaly_score": float(np.max(scores)),
        "faulty_window_fraction": faulty_fraction,
        "window_scores": scores,
        "window_predictions": window_predictions
    }

    return result


# ---------------------------------------------------------
# SIMPLE COMMAND-LINE TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    detector = load_detector()

    print("\nPrediction function is ready.")

    print(
        "To predict a signal, call:"
    )

    print(
        "predict_vibration(signal, original_sampling_rate, detector)"
    )
