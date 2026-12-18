"""
Production-facing prediction integration for the bearing dashboard.

The inference algorithm is imported unchanged from
notebooks/predict_vibration.py. This module adds bundle validation,
motor-specific bundle resolution, Streamlit caching, and clear errors.
"""

from __future__ import annotations

import importlib.util
import numbers
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import re
import torch

from src import config
from src.adaptation import (
    AdaptationError,
    sanitize_filename,
    validate_prediction_bundle,
)
from src.adaptation import (
    _select_longest_segment,
    _validate_time_base,
    extract_vibration_and_time,
    find_clean_segments,
)
from src.resample import to_12k


class PredictionError(RuntimeError):
    """Base class for prediction integration errors."""


class MissingBundleError(PredictionError):
    """Raised when a requested deployment bundle cannot be found."""


class IncompatibleBundleError(PredictionError):
    """Raised when a bundle cannot be used by the validated pipeline."""


class InvalidSignalError(PredictionError):
    """Raised when an input signal or sampling rate is invalid."""


PROJECT_ROOT = config.PROJECT_ROOT
VALIDATED_PREDICTOR_PATH = (
    PROJECT_ROOT / "notebooks" / "predict_vibration.py"
)


def _load_validated_predictor():
    """Load the existing validated implementation without changing it."""

    if not VALIDATED_PREDICTOR_PATH.is_file():
        raise PredictionError(
            "The validated prediction implementation was not found at "
            f"{VALIDATED_PREDICTOR_PATH}"
        )

    module_name = "_bearing_validated_predict_vibration"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    spec = importlib.util.spec_from_file_location(
        module_name,
        VALIDATED_PREDICTOR_PATH,
    )
    if spec is None or spec.loader is None:
        raise PredictionError(
            "The validated prediction implementation could not be loaded."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_VALIDATED_PREDICTOR = _load_validated_predictor()


def resolve_bundle_path(
    bundle_path: Optional[Union[str, Path]] = None,
    motor_id: Optional[str] = None,
    operating_condition: Optional[str] = None,
) -> Path:
    """Resolve the default, explicit, or motor-specific bundle path."""

    if bundle_path is not None and (motor_id is not None or operating_condition is not None):
        raise PredictionError(
            "Pass either bundle_path or motor_id/operating_condition, not both."
        )

    if motor_id is not None or operating_condition is not None:
        if motor_id is None or operating_condition is None:
            raise PredictionError(
                "Both motor_id and operating_condition are required "
                "for a motor-specific bundle."
            )

        try:
            safe_motor = sanitize_filename(motor_id)
            safe_condition = sanitize_filename(operating_condition)
        except AdaptationError as exc:
            raise PredictionError(str(exc)) from exc

        path = (
            config.BUNDLES_DIR.resolve()
            / safe_motor
            / f"{safe_condition}.pth"
        ).resolve()
    else:
        path = (
            Path(bundle_path).resolve()
            if bundle_path is not None
            else config.DEFAULT_BUNDLE_PATH.resolve()
        )

    if not path.is_file():
        raise MissingBundleError(
            f"Deployment bundle not found: {path}"
        )

    return path


def load_motor_bundle(
    motor_id: str,
    operating_condition: str,
) -> Dict[str, Any]:
    """Load and validate a motor-specific adaptation bundle."""

    path = resolve_bundle_path(
        motor_id=motor_id,
        operating_condition=operating_condition,
    )
    return load_detector(path)


def _validate_and_load_bundle(path: Path) -> Dict[str, Any]:
    try:
        bundle = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except Exception as exc:
        raise IncompatibleBundleError(
            f"The bundle could not be read: {path.name}"
        ) from exc

    if not isinstance(bundle, dict):
        raise IncompatibleBundleError(
            f"The bundle is not a valid dictionary: {path}"
        )

    try:
        validate_prediction_bundle(bundle)
    except AdaptationError as exc:
        raise IncompatibleBundleError(
            f"Incompatible bundle {path.name}: {exc}"
        ) from exc

    mean = bundle["healthy_mean"]
    precision = bundle["precision"]
    threshold = bundle["threshold"]

    if not torch.isfinite(mean).all().item():
        raise IncompatibleBundleError(
            f"Incompatible bundle {path.name}: healthy_mean contains "
            "NaN or infinite values."
        )
    if not torch.isfinite(precision).all().item():
        raise IncompatibleBundleError(
            f"Incompatible bundle {path.name}: precision contains "
            "NaN or infinite values."
        )
    if not isinstance(threshold, numbers.Real) and not isinstance(
        threshold, (np.floating, np.integer)
    ):
        raise IncompatibleBundleError(
            f"Incompatible bundle {path.name}: threshold is not numeric."
        )
    if not np.isfinite(float(threshold)):
        raise IncompatibleBundleError(
            f"Incompatible bundle {path.name}: threshold is not finite."
        )

    try:
        detector = _VALIDATED_PREDICTOR.load_detector(path)
    except KeyError as exc:
        raise IncompatibleBundleError(
            f"Incompatible bundle {path.name}: missing required value {exc}."
        ) from exc
    except Exception as exc:
        raise IncompatibleBundleError(
            f"The bundle could not initialize the prediction detector: "
            f"{path.name}"
        ) from exc

    return {
        "detector": detector,
        "bundle": bundle,
        "bundle_path": path,
    }


def _load_detector_uncached(
    bundle_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    path = resolve_bundle_path(bundle_path=bundle_path)
    return _validate_and_load_bundle(path)


try:
    import streamlit as _streamlit

    load_detector = _streamlit.cache_resource(
        show_spinner=False
    )(_load_detector_uncached)
except (ImportError, AttributeError):
    load_detector = _load_detector_uncached


def predict_vibration(
    signal: Any,
    original_sampling_rate: Any,
    bundle_path: Optional[Union[str, Path]] = None,
    motor_id: Optional[str] = None,
    operating_condition: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the existing prediction pipeline for one vibration recording."""

    try:
        sampling_rate = float(original_sampling_rate)
    except (TypeError, ValueError) as exc:
        raise InvalidSignalError(
            "original_sampling_rate must be a positive number."
        ) from exc

    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise InvalidSignalError(
            "original_sampling_rate must be a positive finite number."
        )

    try:
        signal_array = np.asarray(signal, dtype=np.float64).flatten()
    except (TypeError, ValueError) as exc:
        raise InvalidSignalError(
            "The vibration signal must contain numeric samples."
        ) from exc

    if signal_array.size == 0:
        raise InvalidSignalError("Input vibration signal is empty.")
    if not np.isfinite(signal_array).all():
        raise InvalidSignalError(
            "Input vibration signal contains NaN or infinite values."
        )

    if bundle_path is not None and (
        motor_id is not None or operating_condition is not None
    ):
        raise PredictionError(
            "Pass either bundle_path or motor_id/operating_condition, not both."
        )

    if motor_id is not None or operating_condition is not None:
        path = resolve_bundle_path(
            motor_id=motor_id,
            operating_condition=operating_condition,
        )
    else:
        path = resolve_bundle_path(bundle_path=bundle_path)

    loaded = load_detector(path)
    detector = loaded["detector"]
    bundle = loaded["bundle"]

    try:
        result = _VALIDATED_PREDICTOR.predict_vibration(
            signal_array,
            sampling_rate,
            detector,
        )
    except AdaptationError as exc:
        raise PredictionError(str(exc)) from exc
    except ValueError as exc:
        raise InvalidSignalError(str(exc)) from exc
    except Exception as exc:
        raise PredictionError(
            f"Prediction failed: {exc}"
        ) from exc

    result["bundle_path"] = str(path)
    result["bundle_name"] = bundle.get("bundle_name")
    result["bundle_version"] = bundle.get("bundle_version")
    result["reference_dataset"] = bundle.get("reference_dataset")
    result["motor_id"] = bundle.get("motor_id")
    result["motor_name"] = bundle.get("motor_name")
    result["operating_condition"] = bundle.get("operating_condition")
    result["threshold_percentile"] = bundle.get("threshold_percentile")
    result["calibration_far"] = bundle.get("calibration_far")
    result["feature_dimensions"] = int(
        bundle["feature_dimensions"]
    )
    result["sampling_rate"] = int(bundle["sampling_rate"])
    result["window_size"] = int(bundle["window_size"])
    result["window_step"] = int(bundle["window_step"])
    result["original_sampling_rate"] = sampling_rate
    result["validation_note"] = bundle.get("validation_note")

    return result


_CONDITION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"N\d{2}_M\d{2}_F\d{2}"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def infer_recording_condition(file_name: Any) -> Optional[str]:
    """
    Infer a recording condition only when an explicit operating-condition
    token is present in the filename.
    """

    name = str(file_name or "")
    match = _CONDITION_PATTERN.search(name)
    if not match:
        return None
    return match.group(0).upper()


def safe_upload_name(file_name: Any) -> str:
    """Return a single non-empty safe basename for uploaded MAT files."""

    name = str(file_name or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    if not name:
        raise InvalidSignalError("Uploaded filename is empty or unsafe.")
    if not name.lower().endswith(".mat"):
        raise InvalidSignalError("Uploaded file must have a .mat extension.")
    return name[:180]


def condition_mismatch(file_name: Any, selected_condition: Any) -> Optional[dict]:
    """Return mismatch metadata when a filename and selection clearly differ."""

    inferred = infer_recording_condition(file_name)
    selected = str(selected_condition or "").strip().upper()

    if inferred is None or not selected:
        return None
    if inferred == selected:
        return None

    return {
        "inferred_condition": inferred,
        "selected_condition": selected_condition,
    }


def prepare_mat_recording(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Validate and reconstruct one MAT recording using the existing adaptation
    timing, clean-segment, and 12 kHz resampling rules.
    """

    path = Path(file_path)

    try:
        timestamps, signal = extract_vibration_and_time(path)
        timing = _validate_time_base(path.name, timestamps, signal)
        segments, bad_intervals, interval_count = find_clean_segments(
            timestamps
        )
        used = _select_longest_segment(path.name, segments)

        clean_time = timestamps[
            used["start_sample"]:used["end_sample"]
        ]
        clean_signal = signal[
            used["start_sample"]:used["end_sample"]
        ]
        resampled = to_12k(clean_time, clean_signal)
        resampled = np.asarray(
            resampled,
            dtype=np.float64,
        ).flatten()

        if resampled.size == 0 or not np.isfinite(resampled).all():
            raise InvalidSignalError(
                f"{path.name}: resampling produced an empty or "
                "non-finite signal."
            )

    except InvalidSignalError:
        raise
    except AdaptationError as exc:
        raise InvalidSignalError(str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise InvalidSignalError(
            f"{path.name}: {exc}"
        ) from exc

    return {
        "signal": resampled,
        "original_sampling_rate": config.TARGET_SAMPLING_RATE,
        "estimated_sampling_rate_hz": timing[
            "estimated_sampling_rate_hz"
        ],
        "original_samples": timing["original_samples"],
        "clean_duration_s": used["duration_s"],
        "bad_intervals": bad_intervals,
        "interval_count": interval_count,
        "resampled_samples": int(len(resampled)),
    }
