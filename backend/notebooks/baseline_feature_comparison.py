
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.stats import kurtosis, skew
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT
    / "data"
    / "paderborn"
    / "processed"
    / "unseen_bearing_evaluation"
)

DATA_FILE = DATA_DIR / "unseen_bearing_windows.npz"
METADATA_FILE = DATA_DIR / "unseen_bearing_metadata.csv"
K003_SPLIT_FILE = DATA_DIR / "k003_calibration_split.csv"

MODEL_FILE = PROJECT / "models" / "cwru_source_model.pth"

RESULTS_DIR = PROJECT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 256
THRESHOLD_PERCENTILE = 99
RANDOM_SEED = 42
FS = 12000


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

DEVICE = torch.device("cpu")

print("Device:", DEVICE)


# ============================================================
# 3. CNN ARCHITECTURE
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
        features = self.features(x)
        return self.classifier(features.flatten(start_dim=1))


# ============================================================
# 4. LOAD TRAINED CNN AND INITIALIZE RANDOM CNN
# ============================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=False,
)

state_dict = checkpoint["model_state_dict"]

trained_model = BearingCNN().to(DEVICE)
trained_model.load_state_dict(state_dict)
trained_model.eval()

# Fixed random initialization. No training is performed.
torch.manual_seed(RANDOM_SEED)

random_model = BearingCNN().to(DEVICE)
random_model.eval()

print("Trained CNN loaded.")
print("Random CNN initialized.")


# ============================================================
# 5. CNN FEATURE EXTRACTION
# ============================================================

def extract_cnn_features(model, X):

    batches = []

    model.eval()

    with torch.no_grad():

        for start in range(0, len(X), BATCH_SIZE):

            batch = torch.tensor(
                X[start:start + BATCH_SIZE, None, :],
                dtype=torch.float32,
                device=DEVICE,
            )

            features = model.features(batch)
            features = features.flatten(start_dim=1)

            batches.append(features.cpu().numpy())

    return np.concatenate(batches, axis=0)


# ============================================================
# 6. HAND-CRAFTED FEATURE EXTRACTION
# ============================================================

def extract_handcrafted_features(X):

    feature_rows = []

    for signal in X:

        signal = signal.astype(np.float64)

        eps = 1e-12

        rms = np.sqrt(np.mean(signal ** 2))
        std = np.std(signal)

        crest_factor = (
            np.max(np.abs(signal)) / (rms + eps)
        )

        signal_skew = skew(signal)
        signal_kurtosis = kurtosis(
            signal,
            fisher=False,
        )

        # Frequency-domain energy ratios
        spectrum = np.abs(np.fft.rfft(signal)) ** 2
        frequencies = np.fft.rfftfreq(
            len(signal),
            d=1.0 / FS,
        )

        bands = [
            (0, 500),
            (500, 1500),
            (1500, 3000),
            (3000, 6001),
        ]

        total_energy = np.sum(spectrum) + eps

        band_energies = []

        for low, high in bands:

            mask = (
                (frequencies >= low)
                & (frequencies < high)
            )

            energy = np.sum(spectrum[mask])
            band_energies.append(
                energy / total_energy
            )

        row = [
            rms,
            std,
            crest_factor,
            signal_skew,
            signal_kurtosis,
            *band_energies,
        ]

        feature_rows.append(row)

    return np.asarray(feature_rows, dtype=np.float64)


# ============================================================
# 7. LOAD DATA AND ASSIGNMENTS
# ============================================================

print("\nLoading Paderborn data...")

data = np.load(DATA_FILE)

X = data["X_signal"].astype(np.float32)

metadata = pd.read_csv(METADATA_FILE)
k003_assignments = pd.read_csv(K003_SPLIT_FILE)

assert len(X) == len(metadata)
assert k003_assignments["recording_id"].is_unique

metadata["k003_role"] = metadata["recording_id"].map(
    dict(
        zip(
            k003_assignments["recording_id"],
            k003_assignments["k003_role"],
        )
    )
)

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

k003_cal_mask = (
    (metadata["condition"] == "K003")
    & (
        metadata["k003_role"]
        == "target_healthy_calibration"
    )
)

k003_test_mask = (
    (metadata["condition"] == "K003")
    & (
        metadata["k003_role"]
        == "final_healthy_test"
    )
)

faulty_test_mask = (
    metadata["condition"].isin(["KA03", "KI03"])
    & (
        metadata["split"] == "unseen_target_test"
    )
)

test_mask = k003_test_mask | faulty_test_mask

assert not (
    set(metadata.loc[k003_cal_mask, "recording_id"])
    & set(metadata.loc[test_mask, "recording_id"])
)

X_fit = X[fit_mask]
X_k002_cal = X[k002_cal_mask]
X_k003_cal = X[k003_cal_mask]
X_test = X[test_mask]

meta_test = metadata.loc[test_mask].copy().reset_index(drop=True)
y_test = meta_test["label"].to_numpy(dtype=int)

print("Reference fitting windows:", len(X_fit))
print("K002 calibration windows:", len(X_k002_cal))
print("K003 calibration windows:", len(X_k003_cal))
print("Final test windows:", len(X_test))


# ============================================================
# 8. EXTRACT ALL THREE FEATURE TYPES
# ============================================================

print("\nExtracting trained CNN features...")

trained_fit = extract_cnn_features(trained_model, X_fit)
trained_k002 = extract_cnn_features(trained_model, X_k002_cal)
trained_k003 = extract_cnn_features(trained_model, X_k003_cal)
trained_test = extract_cnn_features(trained_model, X_test)

print("Extracting random CNN features...")

random_fit = extract_cnn_features(random_model, X_fit)
random_k002 = extract_cnn_features(random_model, X_k002_cal)
random_k003 = extract_cnn_features(random_model, X_k003_cal)
random_test = extract_cnn_features(random_model, X_test)

print("Extracting hand-crafted features...")

hand_fit = extract_handcrafted_features(X_fit)
hand_k002 = extract_handcrafted_features(X_k002_cal)
hand_k003 = extract_handcrafted_features(X_k003_cal)
hand_test = extract_handcrafted_features(X_test)


# ============================================================
# 9. COMMON EVALUATION PROCEDURE
# ============================================================

def evaluate_method(
    method_name,
    F_fit,
    F_k002_cal,
    F_k003_cal,
    F_test,
):

    print("\nEvaluating:", method_name)

    covariance_model = LedoitWolf()
    covariance_model.fit(F_fit)

    healthy_mean = covariance_model.location_
    precision = covariance_model.precision_

    def score(features):

        difference = features - healthy_mean

        scores = np.einsum(
            "bi,ij,bj->b",
            difference,
            precision,
            difference,
        )

        return np.maximum(scores, 0)

    k002_scores = score(F_k002_cal)
    k003_scores = score(F_k003_cal)

    calibration_scores = np.concatenate([
        k002_scores,
        k003_scores,
    ])

    threshold = np.percentile(
        calibration_scores,
        THRESHOLD_PERCENTILE,
    )

    test_scores = score(F_test)

    predictions = (
        test_scores > threshold
    ).astype(int)

    calibration_far = np.mean(
        calibration_scores > threshold
    )

    # Window-level metrics
    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    auc = roc_auc_score(y_test, test_scores)

    healthy_mask = y_test == 0

    false_alarm_rate = np.mean(
        predictions[healthy_mask] == 1
    )

    # Recording-level decision:
    # More than 50% of windows must be anomalous.
    recording_results = meta_test[
        ["recording_id", "condition", "label"]
    ].copy()

    recording_results["prediction"] = predictions

    recording_results = (
        recording_results
        .groupby(
            ["recording_id", "condition", "label"],
            as_index=False,
        )
        .agg(
            alarm_fraction=("prediction", "mean")
        )
    )

    recording_results["recording_prediction"] = (
        recording_results["alarm_fraction"] > 0.50
    ).astype(int)

    recording_accuracy = accuracy_score(
        recording_results["label"],
        recording_results["recording_prediction"],
    )

    result = {
        "method": method_name,
        "feature_dimensions": F_fit.shape[1],
        "threshold": threshold,
        "calibration_FAR": calibration_far,
        "window_accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "fault_recall": recall,
        "F1": f1,
        "ROC_AUC": auc,
        "healthy_FAR": false_alarm_rate,
        "recording_accuracy": recording_accuracy,
    }

    print("Feature dimensions:", F_fit.shape[1])
    print("Threshold:", round(threshold, 4))
    print("Calibration FAR:", round(calibration_far, 4))
    print("Window accuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("Healthy FAR:", round(false_alarm_rate, 4))
    print("Fault recall:", round(recall, 4))
    print("ROC AUC:", round(auc, 4))
    print("Recording accuracy:", round(recording_accuracy, 4))

    return result


# ============================================================
# 10. RUN BASELINE COMPARISON
# ============================================================

results = []

results.append(
    evaluate_method(
        "Handcrafted",
        hand_fit,
        hand_k002,
        hand_k003,
        hand_test,
    )
)

results.append(
    evaluate_method(
        "Random_CNN",
        random_fit,
        random_k002,
        random_k003,
        random_test,
    )
)

results.append(
    evaluate_method(
        "Trained_CWRU_CNN",
        trained_fit,
        trained_k002,
        trained_k003,
        trained_test,
    )
)


# ============================================================
# 11. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

output_file = (
    RESULTS_DIR / "baseline_feature_comparison.csv"
)

results_df.to_csv(output_file, index=False)

print("\n" + "=" * 70)
print("FINAL BASELINE COMPARISON")
print("=" * 70)

print(
    results_df.round(4).to_string(index=False)
)

print("\nSaved results to:")
print(output_file)

print("\nBASELINE COMPARISON COMPLETED.")
