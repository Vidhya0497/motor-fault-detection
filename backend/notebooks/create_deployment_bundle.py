
from pathlib import Path
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT / "data" / "models" / "cwru_source_model.pth"
REFERENCE_PATH = PROJECT / "data" / "models" / "paderborn_healthy_reference.npz"

OUTPUT_PATH = PROJECT / "data" / "models" / "paderborn_deployment_bundle.pth"

print("Loading frozen CWRU CNN...")
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

model_state = checkpoint["model_state_dict"]

print("Loading Paderborn healthy reference...")
reference = np.load(REFERENCE_PATH)

healthy_mean = reference["healthy_mean"]
precision = reference["precision"]
threshold = float(reference["threshold"])

# --------------------------------------------------
# Validate reference
# --------------------------------------------------

assert healthy_mean.shape == (64,)
assert precision.shape == (64, 64)
assert int(reference["feature_dimensions"]) == 64
assert int(reference["threshold_percentile"]) == 99
assert abs(threshold - 155.2152557373047) < 0.001

assert np.isfinite(healthy_mean).all()
assert np.isfinite(precision).all()
assert np.isfinite(threshold)

print("Reference validation passed.")

# --------------------------------------------------
# Create deployment bundle
# --------------------------------------------------

bundle = {
    "bundle_name": "Paderborn Healthy Reference Detector",
    "bundle_version": "1.0",

    "model_state_dict": model_state,
    "model_config": checkpoint["model_config"],

    "healthy_mean": torch.tensor(
        healthy_mean,
        dtype=torch.float64
    ),

    "precision": torch.tensor(
        precision,
        dtype=torch.float64
    ),

    "threshold": threshold,
    "threshold_percentile": int(
        reference["threshold_percentile"]
    ),

    "calibration_far": float(
        reference["calibration_far"]
    ),

    "calibration_windows": int(
        reference["calibration_windows"]
    ),

    "feature_dimensions": 64,

    "sampling_rate": 12000,
    "window_size": 2048,
    "window_overlap": 0.50,
    "window_step": 1024,

    "normalization": "per-window z-score",
    "feature_extractor": "Frozen original CWRU CNN",
    "reference_dataset": "Paderborn K002 healthy",

    "threshold_policy": (
        "Fixed 99th percentile of Paderborn healthy calibration scores"
    ),

    "validation_note": (
        "Validated on selected Paderborn recordings. "
        "Known failure in N09_M07_F10 and MFPT external evaluation. "
        "Not validated for arbitrary motors or operating conditions."
    )
}

torch.save(bundle, OUTPUT_PATH)

print("\nDeployment bundle saved:")
print(OUTPUT_PATH)

print("\nBundle information")
print("=" * 55)

for key, value in bundle.items():
    if isinstance(value, torch.Tensor):
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}")
    elif key == "model_state_dict":
        print(f"{key}: {len(value)} parameter entries")
    else:
        print(f"{key}: {value}")

print("\nDEPLOYMENT BUNDLE CREATED SUCCESSFULLY")
