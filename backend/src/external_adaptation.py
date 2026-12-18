
"""
Healthy-reference adaptation for external CSV vibration datasets.

The original CWRU CNN remains frozen.
Only the healthy feature distribution and calibration threshold
are fitted using the new motor's healthy recordings.

Reference and calibration recordings must be independent.
Faulty recordings must never be used during adaptation.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src import config
from src.adaptation import (
    AdaptationError,
    _calibration_threshold,
    _fit_reference,
    _frozen_state_dict,
    extract_features,
    load_frozen_cnn,
    mahalanobis_scores,
    save_healthy_bundle,
    validate_prediction_bundle,
)
from src.external_data import read_external_csv
from src.external_preprocessing import preprocess_external_signal


MIN_REFERENCE_RECORDINGS = 1
MIN_CALIBRATION_RECORDINGS = 1


def process_external_healthy_recording(
    file_path: str | Path,
    signal_column: str,
    sampling_rate: float,
    skiprows: int = 0,
) -> dict:
    """
    Read and preprocess one healthy external CSV recording.

    The output windows are resampled to 12 kHz and normalized
    using the same 2048-sample, 50%-overlap convention.
    """

    path = Path(file_path)

    try:
        recording = read_external_csv(
            file_path=path,
            signal_column=signal_column,
            sampling_rate=sampling_rate,
            skiprows=skiprows,
        )

        processed = preprocess_external_signal(
            recording["signal"],
            recording["sampling_rate"],
        )

    except Exception as exc:
        raise AdaptationError(
            f"Could not process healthy recording "
            f"{path.name}: {exc}"
        ) from exc

    return {
        "recording_id": recording["filename"],
        "signal_column": signal_column,
        "original_sampling_rate": float(
            recording["sampling_rate"]
        ),
        "duration_seconds": float(
            recording["duration_seconds"]
        ),
        "windows": processed["windows"],
        "number_of_windows": int(
            processed["number_of_windows"]
        ),
        "resampled_sample_count": int(
            processed["resampled_sample_count"]
        ),
    }


def extract_external_recording_features(
    model,
    processed_recordings: list[dict],
) -> tuple[list[dict], np.ndarray]:
    """
    Extract 64-dimensional frozen-CNN features.

    Recording boundaries are preserved in the returned list.
    """

    if not processed_recordings:
        raise AdaptationError(
            "No processed recordings were available "
            "for feature extraction."
        )

    ordered = []
    feature_groups = []

    for item in processed_recordings:
        windows = item["windows"]

        if len(windows) == 0:
            raise AdaptationError(
                f"Recording {item['recording_id']} "
                "has no usable windows."
            )

        features = extract_features(model, windows)

        if features.shape != (
            len(windows),
            config.FEATURE_DIMENSIONS,
        ):
            raise AdaptationError(
                f"Unexpected feature shape for "
                f"{item['recording_id']}."
            )

        updated = dict(item)
        updated["features"] = features

        ordered.append(updated)
        feature_groups.append(features)

    combined = np.concatenate(feature_groups, axis=0)

    if not np.isfinite(combined).all():
        raise AdaptationError(
            "External CNN features contain non-finite values."
        )

    return ordered, combined


def _validate_recording_groups(
    reference_files,
    calibration_files,
):
    """Ensure the same recording is not used in both groups."""

    reference_paths = [Path(p).resolve() for p in reference_files]
    calibration_paths = [
        Path(p).resolve() for p in calibration_files
    ]

    if not reference_paths:
        raise AdaptationError(
            "At least one healthy reference recording is required."
        )

    if len(reference_paths) < MIN_REFERENCE_RECORDINGS:
        raise AdaptationError(
            "At least one independent healthy reference recording "
            "is required."
        )

    if len(calibration_paths) < MIN_CALIBRATION_RECORDINGS:
        raise AdaptationError(
            "At least one separate healthy calibration recording "
            "is required."
        )

    if len(set(reference_paths)) != len(reference_paths):
        raise AdaptationError(
            "Duplicate files were supplied for reference fitting."
        )

    if len(set(calibration_paths)) != len(calibration_paths):
        raise AdaptationError(
            "Duplicate files were supplied for calibration."
        )

    overlap = set(reference_paths).intersection(
        calibration_paths
    )

    if overlap:
        raise AdaptationError(
            "A recording cannot be used for both reference fitting "
            "and threshold calibration."
        )

    return reference_paths, calibration_paths


def _process_recording_group(
    file_paths,
    signal_column,
    sampling_rate,
    skiprows,
    role,
):
    """Process every recording in one independent group."""

    processed = []

    for path in file_paths:
        try:
            item = process_external_healthy_recording(
                file_path=path,
                signal_column=signal_column,
                sampling_rate=sampling_rate,
                skiprows=skiprows,
            )

            item["role"] = role
            processed.append(item)

        except AdaptationError:
            raise

        except Exception as exc:
            raise AdaptationError(
                f"Failed to process {role} recording "
                f"{Path(path).name}: {exc}"
            ) from exc

    return processed


def _build_external_bundle(
    checkpoint,
    model,
    healthy_mean,
    precision,
    threshold,
    percentile,
    false_alarm_rate,
    reference_windows,
    calibration_windows,
    motor_id,
    motor_name,
    operating_condition,
    signal_column,
    sampling_rate,
    reference_ids,
    calibration_ids,
    source_recordings,
):
    """Build a prediction-compatible external CSV bundle."""

    model_config = dict(
        checkpoint.get("model_config") or {}
    )

    if not model_config:
        model_config = {
            "input_length": int(config.WINDOW_SIZE),
            "classes": 2,
        }

    bundle = {
        "bundle_name": (
            f"{motor_name} {operating_condition} "
            "external CSV healthy reference"
        ),
        "bundle_version": "1.0",
        "model_state_dict": _frozen_state_dict(model),
        "model_config": model_config,

        "healthy_mean": torch.tensor(
            healthy_mean,
            dtype=torch.float64,
        ),
        "precision": torch.tensor(
            precision,
            dtype=torch.float64,
        ),

        "threshold": float(threshold),
        "threshold_percentile": int(round(percentile)),
        "calibration_far": float(false_alarm_rate),

        "calibration_windows": int(calibration_windows),
        "reference_windows": int(reference_windows),

        "feature_dimensions": int(
            config.FEATURE_DIMENSIONS
        ),

        "sampling_rate": int(
            config.TARGET_SAMPLING_RATE
        ),
        "window_size": int(config.WINDOW_SIZE),
        "window_overlap": float(config.WINDOW_OVERLAP),
        "window_step": int(config.WINDOW_STEP),

        "normalization": "per-window z-score",
        "feature_extractor": "Frozen original CWRU CNN",

        "reference_dataset": (
            f"{motor_name} / {operating_condition} "
            "external healthy CSV recordings"
        ),

        "threshold_policy": (
            f"Fixed {int(round(percentile))}th percentile of "
            "Mahalanobis scores from independent healthy "
            "calibration recordings"
        ),

        "validation_note": (
            "External CSV motor-specific healthy reference built "
            "using the frozen original CWRU CNN. The original CNN "
            "was not retrained. This bundle applies only to the "
            "named motor, operating condition, selected signal "
            "channel and compatible measurement setup. "
            "Independent faulty-recording validation is required."
        ),

        "motor_id": str(motor_id),
        "motor_name": str(motor_name),
        "operating_condition": str(operating_condition),

        "reference_recordings": list(reference_ids),
        "calibration_recordings": list(calibration_ids),

        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),

        "source_recordings": source_recordings,

        "preprocessing": {
            "input_format": "CSV",
            "signal_column": str(signal_column),
            "original_sampling_rate_hz": float(
                sampling_rate
            ),
            "target_sampling_rate_hz": int(
                config.TARGET_SAMPLING_RATE
            ),
            "window_size": int(config.WINDOW_SIZE),
            "window_overlap": float(config.WINDOW_OVERLAP),
            "window_step": int(config.WINDOW_STEP),
            "normalization": "per-window z-score",
            "resampling": "scipy.signal.resample_poly",
            "feature_extractor": "Frozen original CWRU CNN",
            "covariance": "Ledoit-Wolf",
            "score": (
                "Squared Mahalanobis distance using the "
                "healthy reference precision matrix"
            ),
            "reference_and_calibration_are_recording_disjoint": True,
        },
    }

    validate_prediction_bundle(bundle)

    return bundle


def build_external_healthy_reference(
    reference_files,
    calibration_files,
    motor_id: str,
    motor_name: str,
    operating_condition: str,
    signal_column: str,
    sampling_rate: float,
    threshold_percentile: int = 99,
    skiprows: int = 0,
    source_model_path: Optional[str | Path] = None,
):
    """
    Build a motor-specific healthy reference from external CSV files.

    reference_files:
        Independent healthy recordings used to fit the reference.

    calibration_files:
        Different healthy recordings used only to calibrate
        the fixed anomaly threshold.

    Faulty recordings must not be included.
    """

    reference_paths, calibration_paths = (
        _validate_recording_groups(
            reference_files,
            calibration_files,
        )
    )

    if not str(motor_id).strip():
        raise AdaptationError("Motor ID is required.")

    if not str(motor_name).strip():
        raise AdaptationError("Motor name is required.")

    if not str(operating_condition).strip():
        raise AdaptationError(
            "Operating condition is required."
        )

    if not str(signal_column).strip():
        raise AdaptationError(
            "A vibration signal column must be selected."
        )

    try:
        sampling_rate = float(sampling_rate)
    except (TypeError, ValueError) as exc:
        raise AdaptationError(
            "Sampling rate must be a valid number."
        ) from exc

    if not np.isfinite(sampling_rate) or not (
        0 < sampling_rate <= config.TARGET_SAMPLING_RATE
    ):
        raise AdaptationError(
            "Sampling rate must be greater than zero and "
            "at most 12,000 Hz."
        )

    if not isinstance(skiprows, int) or skiprows < 0:
        raise AdaptationError(
            "skiprows must be a non-negative integer."
        )

    # Validate the percentile before processing large recordings.
    if (
        not isinstance(threshold_percentile, int)
        or not 0 <= threshold_percentile <= 100
    ):
        raise AdaptationError(
            "Threshold percentile must be a whole number "
            "between 0 and 100."
        )

    reference_processed = _process_recording_group(
        reference_paths,
        signal_column,
        sampling_rate,
        skiprows,
        "reference-fitting",
    )

    calibration_processed = _process_recording_group(
        calibration_paths,
        signal_column,
        sampling_rate,
        skiprows,
        "calibration",
    )

    try:
        model, checkpoint = load_frozen_cnn(
            source_model_path
        )

        reference_processed, reference_features = (
            extract_external_recording_features(
                model,
                reference_processed,
            )
        )

        calibration_processed, calibration_features = (
            extract_external_recording_features(
                model,
                calibration_processed,
            )
        )

        if len(reference_features) < config.FEATURE_DIMENSIONS:
            raise AdaptationError(
                "At least 64 healthy reference windows are "
                "required for covariance fitting."
            )

        healthy_mean, precision = _fit_reference(
            reference_features
        )

        calibration_scores = mahalanobis_scores(
            calibration_features,
            healthy_mean,
            precision,
        )

        threshold, false_alarm_rate, percentile = (
            _calibration_threshold(
                calibration_scores,
                threshold_percentile,
            )
        )

    except AdaptationError:
        raise

    except Exception as exc:
        raise AdaptationError(
            "External healthy-reference adaptation failed: "
            f"{exc}"
        ) from exc

    reference_ids = [
        item["recording_id"]
        for item in reference_processed
    ]

    calibration_ids = [
        item["recording_id"]
        for item in calibration_processed
    ]

    source_recordings = []

    for item in (
        reference_processed + calibration_processed
    ):
        source_recordings.append({
            "recording_id": item["recording_id"],
            "role": item["role"],
            "signal_column": item["signal_column"],
            "original_sampling_rate_hz": (
                item["original_sampling_rate"]
            ),
            "duration_s": item["duration_seconds"],
            "windows": item["number_of_windows"],
        })

    reference_window_count = len(reference_features)
    calibration_window_count = len(calibration_features)

    healthy_duration = float(sum(
        item["duration_seconds"]
        for item in reference_processed + calibration_processed
    ))

    bundle = _build_external_bundle(
        checkpoint=checkpoint,
        model=model,
        healthy_mean=healthy_mean,
        precision=precision,
        threshold=threshold,
        percentile=percentile,
        false_alarm_rate=false_alarm_rate,
        reference_windows=reference_window_count,
        calibration_windows=calibration_window_count,
        motor_id=motor_id,
        motor_name=motor_name,
        operating_condition=operating_condition,
        signal_column=signal_column,
        sampling_rate=sampling_rate,
        reference_ids=reference_ids,
        calibration_ids=calibration_ids,
        source_recordings=source_recordings,
    )

    return {
        "bundle": bundle,
        "motor_id": motor_id,
        "motor_name": motor_name,
        "operating_condition": operating_condition,
        "signal_column": signal_column,
        "sampling_rate": sampling_rate,
        "reference_recordings": reference_ids,
        "calibration_recordings": calibration_ids,
        "reference_windows": int(reference_window_count),
        "calibration_windows": int(calibration_window_count),
        "healthy_duration_s": healthy_duration,
        "threshold": float(threshold),
        "threshold_percentile": int(round(percentile)),
        "calibration_far": float(false_alarm_rate),
        "feature_dimensions": int(
            config.FEATURE_DIMENSIONS
        ),
        "source_recordings": source_recordings,
    }


def save_external_healthy_reference(
    result: dict,
    overwrite: bool = False,
):
    """Safely save a newly built external healthy-reference bundle."""

    if not isinstance(result, dict) or "bundle" not in result:
        raise AdaptationError(
            "Invalid external adaptation result."
        )

    return save_healthy_bundle(
        result["bundle"],
        overwrite=overwrite,
    )
