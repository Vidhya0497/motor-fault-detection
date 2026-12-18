"""
Healthy-reference adaptation for one motor and operating condition.

The CWRU 1D CNN stays frozen. This module fits a new healthy feature
distribution and a calibration threshold. It does not retrain the CNN
and it does not modify research artifacts.
"""

import hashlib
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat
from sklearn.covariance import LedoitWolf

from src import config
from src.resample import SRC_FS, to_12k


# Clean-segment rule used by notebooks/find_new_paderborn_clean_segments.py.
# An interval is valid when it is within 5% of the nominal 64 kHz step.
# Only the longest valid segment is resampled, matching
# notebooks/resample_new_paderborn_batch.py. Other segments are recorded
# and are not interpolated across.
INTERVAL_TOLERANCE = 0.05
MIN_CLEAN_DURATION_S = 2.0
MIN_REFERENCE_RECORDINGS = 2
MIN_CALIBRATION_RECORDINGS = 1
FEATURE_BATCH_SIZE = 256
VIBRATION_CHANNEL = "vibration_1"

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")

AUTOMATIC_SPLIT_LIMITATIONS = (
    "Automatic splitting sorts healthy recordings by file path and "
    "assigns a fixed tail portion to threshold calibration. It is not "
    "a random window split. It does not reproduce the N09 self-adapted "
    "experiment, which fit the reference on 10 specific K002 recordings "
    "and calibrated the threshold on 5 specific K003 recordings saved in "
    "results/n09_self_adapted_splits.csv. It does not reproduce the "
    "earlier K002-only unseen-bearing split, and it does not reproduce "
    "the MFPT self-adapted folds, which fit each reference on one "
    "healthy recording. With only a few recordings the requested "
    "calibration fraction is adjusted so that at least two recordings "
    "remain for reference fitting and at least one remains for calibration."
)

EXPLICIT_SPLIT_LIMITATIONS = (
    "The caller supplied separate reference-fitting and calibration "
    "recordings. Windows from one recording are used in only one group. "
    "Supplying K002 files alone does not reproduce the N09 experiment, "
    "because that experiment calibrated the threshold on held-out K003 "
    "recordings."
)


class AdaptationError(Exception):
    """Clear adaptation failure safe to show without a traceback."""

    def __init__(self, message, rejected=None):
        super().__init__(message)
        self.rejected = list(rejected or [])


class BearingCNN(nn.Module):
    """Frozen CWRU architecture used by the prediction pipeline."""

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
        x = self.features(x)
        return self.classifier(x)


def load_frozen_cnn(model_path=None):
    """Load the original CWRU CNN and freeze every parameter."""

    path = Path(model_path) if model_path else config.SOURCE_MODEL_PATH

    if not path.is_file():
        raise AdaptationError(
            f"The frozen CWRU model was not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except Exception as exc:
        raise AdaptationError(
            f"The frozen CWRU model could not be read: {path.name}"
        ) from exc

    if (
        not isinstance(checkpoint, dict)
        or "model_state_dict" not in checkpoint
    ):
        raise AdaptationError(
            "The CWRU model file does not contain model_state_dict."
        )

    model = BearingCNN()

    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as exc:
        raise AdaptationError(
            "The saved CWRU weights do not match the original CNN "
            "architecture. The architecture was not changed."
        ) from exc

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model, checkpoint


def sanitize_filename(value):
    """Turn a motor ID or condition into a single safe path component."""

    text = _UNSAFE_FILENAME.sub("_", str(value).strip())
    text = text.strip("._")

    if not text or text in {".", ".."}:
        raise AdaptationError(
            "The motor ID or operating condition is empty after "
            "removing characters that are unsafe in a file name."
        )

    return text[:80]


def bundle_output_path(motor_id, operating_condition):
    """Return data/app/bundles/<motor_id>/<condition>.pth."""

    safe_motor = sanitize_filename(motor_id)
    safe_condition = sanitize_filename(operating_condition)
    root = config.BUNDLES_DIR.resolve()
    path = (root / safe_motor / f"{safe_condition}.pth").resolve()

    try:
        path.relative_to(root)
    except ValueError as exc:
        raise AdaptationError(
            "The bundle path would leave the application bundle folder."
        ) from exc

    return path


def _as_float64_vector(values, label):
    array = np.asarray(values, dtype=np.float64).flatten()

    if array.size == 0:
        raise AdaptationError(f"{label} is empty.")

    return array


def _channel_names(channels):
    names = []

    for channel in channels:
        if isinstance(channel, dict) and channel.get("Name") is not None:
            names.append(str(channel.get("Name")))

    return names


def _as_channel_list(value, label):
    if isinstance(value, dict):
        return [value]

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if isinstance(value, (list, tuple)):
        return list(value)

    raise AdaptationError(
        f"The MAT file {label} structure is not a list of channels."
    )


def extract_vibration_and_time(file_path):
    """
    Read vibration_1 and the timestamp axis selected by its XIndex.

    Paderborn files store several channels. vibration_1 is not uniformly
    sampled and is not tied to the first time axis.
    """

    path = Path(file_path)

    if not path.is_file():
        raise AdaptationError(f"Recording file was not found: {path}")

    if path.suffix.lower() != ".mat":
        raise AdaptationError(
            f"{path.name} is not a MAT recording."
        )

    try:
        mat = loadmat(path, simplify_cells=True)
    except Exception as exc:
        raise AdaptationError(
            f"{path.name} could not be read as a MAT file."
        ) from exc

    main_keys = [key for key in mat if not str(key).startswith("__")]

    if not main_keys:
        raise AdaptationError(
            f"{path.name} does not contain a MATLAB data structure."
        )

    main = mat[main_keys[0]]

    if not isinstance(main, dict) or "Y" not in main or "X" not in main:
        raise AdaptationError(
            f"{path.name} does not contain X and Y channel structures."
        )

    try:
        channels = _as_channel_list(main["Y"], "Y")
        time_axes = _as_channel_list(main["X"], "X")
    except AdaptationError:
        raise
    except Exception as exc:
        raise AdaptationError(
            f"{path.name} has an unsupported X or Y layout."
        ) from exc

    vibration = None

    for channel in channels:
        if (
            isinstance(channel, dict)
            and channel.get("Name") == VIBRATION_CHANNEL
        ):
            vibration = channel
            break

    if vibration is None:
        available = ", ".join(_channel_names(channels)) or "none"
        raise AdaptationError(
            f"{path.name} does not contain the {VIBRATION_CHANNEL} "
            f"channel. Available channels: {available}."
        )

    if "Data" not in vibration or "XIndex" not in vibration:
        raise AdaptationError(
            f"{path.name} {VIBRATION_CHANNEL} is missing Data or XIndex."
        )

    signal = _as_float64_vector(
        vibration["Data"],
        f"{path.name} {VIBRATION_CHANNEL}",
    )

    try:
        x_index = int(vibration["XIndex"])
    except (TypeError, ValueError) as exc:
        raise AdaptationError(
            f"{path.name} {VIBRATION_CHANNEL} XIndex is not an integer."
        ) from exc

    if x_index < 1 or x_index > len(time_axes):
        raise AdaptationError(
            f"{path.name} {VIBRATION_CHANNEL} XIndex {x_index} does not "
            f"match a timestamp axis. The file has {len(time_axes)} "
            "time axes."
        )

    time_axis = time_axes[x_index - 1]

    if isinstance(time_axis, dict):
        if "Data" not in time_axis:
            raise AdaptationError(
                f"{path.name} timestamp axis {x_index} has no Data field."
            )
        timestamps = _as_float64_vector(
            time_axis["Data"],
            f"{path.name} timestamp axis",
        )
    else:
        timestamps = _as_float64_vector(
            time_axis,
            f"{path.name} timestamp axis",
        )

    if len(signal) != len(timestamps):
        raise AdaptationError(
            f"{path.name} {VIBRATION_CHANNEL} has {len(signal)} samples "
            f"but its timestamp axis has {len(timestamps)} samples."
        )

    return timestamps, signal


def _validate_time_base(file_name, timestamps, signal):
    if len(timestamps) < 2:
        raise AdaptationError(
            f"{file_name} needs at least two vibration samples."
        )

    if not np.isfinite(timestamps).all():
        raise AdaptationError(
            f"{file_name} timestamps contain NaN or infinite values."
        )

    if not np.isfinite(signal).all():
        raise AdaptationError(
            f"{file_name} {VIBRATION_CHANNEL} contains NaN or infinite values."
        )

    intervals = np.diff(timestamps)

    if not np.all(intervals > 0):
        raise AdaptationError(
            f"{file_name} timestamps are not strictly increasing. "
            "Invalid timing regions were not treated as usable data."
        )

    median_interval = float(np.median(intervals))

    if median_interval <= 0:
        raise AdaptationError(
            f"{file_name} median sampling interval is not positive."
        )

    estimated_fs = float(1.0 / median_interval)
    nominal_interval = 1.0 / float(SRC_FS)
    rate_error = abs(estimated_fs - float(SRC_FS)) / float(SRC_FS)

    if rate_error > INTERVAL_TOLERANCE:
        raise AdaptationError(
            f"{file_name} median sampling rate is {estimated_fs:.1f} Hz. "
            f"Healthy-reference reconstruction uses the nominal "
            f"{SRC_FS} Hz grid and accepts median rates within "
            f"{INTERVAL_TOLERANCE:.0%} of that rate. This recording was "
            "rejected instead of being resampled as if it were uniform "
            f"{SRC_FS} Hz data."
        )

    duration_s = float(timestamps[-1] - timestamps[0])

    return {
        "original_samples": int(len(signal)),
        "original_duration_s": duration_s,
        "median_interval_s": median_interval,
        "estimated_sampling_rate_hz": estimated_fs,
        "nominal_interval_s": nominal_interval,
    }


def find_clean_segments(timestamps):
    """
    Return continuous runs whose intervals stay within 5% of 64 kHz.

    Segment bounds follow find_new_paderborn_clean_segments.py:
    end_sample is exclusive.
    """

    timestamps = np.asarray(timestamps, dtype=np.float64).flatten()
    intervals = np.diff(timestamps)
    nominal_interval = 1.0 / float(SRC_FS)

    good_interval = (
        np.abs(intervals - nominal_interval) / nominal_interval
        <= INTERVAL_TOLERANCE
    )

    changes = np.diff(
        np.r_[False, good_interval, False].astype(np.int8)
    )
    boundaries = np.flatnonzero(changes != 0)

    if len(boundaries) % 2 != 0:
        raise AdaptationError(
            "Clean-segment boundaries could not be paired. "
            "No reference was created from this timing pattern."
        )

    segments = []

    for start, end in zip(boundaries[::2], boundaries[1::2]):
        start_sample = int(start)
        end_sample = int(end) + 1

        if end_sample - start_sample < 2:
            continue

        duration_s = float(
            timestamps[end_sample - 1] - timestamps[start_sample]
        )

        segments.append({
            "start_sample": start_sample,
            "end_sample": end_sample,
            "start_time_s": float(timestamps[start_sample]),
            "end_time_s": float(timestamps[end_sample - 1]),
            "duration_s": duration_s,
            "samples": int(end_sample - start_sample),
        })

    bad_interval_count = int(np.count_nonzero(~good_interval))

    return segments, bad_interval_count, int(len(intervals))


def _select_longest_segment(file_name, segments):
    if not segments:
        raise AdaptationError(
            f"{file_name} has no continuous segment whose sampling "
            f"intervals stay within {INTERVAL_TOLERANCE:.0%} of "
            f"{SRC_FS} Hz. Gaps were not interpolated."
        )

    used = max(segments, key=lambda segment: segment["duration_s"])

    if used["duration_s"] < MIN_CLEAN_DURATION_S:
        raise AdaptationError(
            f"{file_name} longest valid segment is "
            f"{used['duration_s']:.3f} seconds, which is below the "
            f"{MIN_CLEAN_DURATION_S:.1f} second minimum used by the "
            "validated resampling pipeline. No samples from invalid "
            "timing gaps were added to extend it."
        )

    return used


def create_windows(signal):
    """2048-sample windows with 50% overlap."""

    signal = np.asarray(signal, dtype=np.float64).flatten()
    window_size = int(config.WINDOW_SIZE)
    step = int(config.WINDOW_STEP)

    if len(signal) < window_size:
        raise AdaptationError(
            f"The resampled signal has {len(signal)} samples. "
            f"At least {window_size} samples are required for one window."
        )

    windows = []

    for start in range(0, len(signal) - window_size + 1, step):
        windows.append(signal[start:start + window_size])

    return np.asarray(windows, dtype=np.float32)


def normalize_windows(windows):
    """
    Per-window z-score used by the prediction function and by
    create_unseen_bearing_dataset.py.

    A near-zero window is skipped and counted. It is not passed to the CNN.
    """

    kept = []
    skipped = 0

    for window in windows:
        window = np.asarray(window, dtype=np.float32)
        standard_deviation = float(window.std())

        if standard_deviation < 1e-8:
            skipped += 1
            continue

        centered = (window - float(window.mean())) / standard_deviation
        kept.append(centered.astype(np.float32))

    if not kept:
        raise AdaptationError(
            "Every window had near-zero standard deviation, so no "
            "features could be extracted."
        )

    return np.asarray(kept, dtype=np.float32), skipped


def extract_features(model, windows):
    """64-dimensional features from the frozen CNN feature stack."""

    if len(windows) == 0:
        raise AdaptationError("No windows were available for feature extraction.")

    features = []

    with torch.no_grad():
        for start in range(0, len(windows), FEATURE_BATCH_SIZE):
            batch = windows[start:start + FEATURE_BATCH_SIZE]
            tensor = torch.from_numpy(batch).unsqueeze(1)
            batch_features = model.features(tensor)
            batch_features = batch_features.flatten(start_dim=1)
            features.append(batch_features.cpu().numpy())

    extracted = np.concatenate(features, axis=0)

    if extracted.shape != (len(windows), config.FEATURE_DIMENSIONS):
        raise AdaptationError(
            "The frozen CNN returned unexpected feature dimensions "
            f"{tuple(extracted.shape)}."
        )

    if not np.isfinite(extracted).all():
        raise AdaptationError(
            "CNN features contain NaN or infinite values."
        )

    return extracted


def mahalanobis_scores(features, healthy_mean, precision):
    """Squared Mahalanobis scores used by predict_vibration.py."""

    difference = features - healthy_mean

    scores = np.einsum(
        "bi,ij,bj->b",
        difference,
        precision,
        difference,
    )

    return np.asarray(scores, dtype=np.float64)


def _signal_sha256(signal):
    array = np.ascontiguousarray(signal)

    return hashlib.sha256(array.tobytes()).hexdigest()


def process_healthy_recording(file_path):
    """
    Validate one healthy MAT file and return normalized windows.

    The returned report records original timing, the segment that was
    kept, and the portions that were excluded.
    """

    path = Path(file_path)
    timestamps, signal = extract_vibration_and_time(path)
    timing = _validate_time_base(path.name, timestamps, signal)
    segments, bad_intervals, interval_count = find_clean_segments(
        timestamps
    )
    used = _select_longest_segment(path.name, segments)

    clean_time = timestamps[used["start_sample"]:used["end_sample"]]
    clean_signal = signal[used["start_sample"]:used["end_sample"]]

    try:
        resampled = to_12k(clean_time, clean_signal)
    except ValueError as exc:
        raise AdaptationError(
            f"{path.name}: the clean segment could not be resampled "
            f"({exc}). Invalid timing was not interpolated."
        ) from exc

    resampled = np.asarray(resampled, dtype=np.float64).flatten()

    if resampled.size == 0 or not np.isfinite(resampled).all():
        raise AdaptationError(
            f"{path.name} resampling produced an empty or non-finite signal."
        )

    try:
        windows = create_windows(resampled)
        normalized, skipped_windows = normalize_windows(windows)
    except AdaptationError as exc:
        raise AdaptationError(f"{path.name}: {exc}") from exc

    covered = np.zeros(len(timestamps), dtype=bool)

    for segment in segments:
        covered[segment["start_sample"]:segment["end_sample"]] = True

    excluded_segments = []

    for segment in segments:
        if segment is used:
            continue

        excluded_segments.append({
            "start_time_s": segment["start_time_s"],
            "end_time_s": segment["end_time_s"],
            "duration_s": segment["duration_s"],
            "samples": segment["samples"],
            "reason": (
                "Valid continuous segment excluded because the validated "
                "pipeline resamples only the longest clean segment."
            ),
        })

    report = {
        "recording_id": path.stem,
        "file_name": path.name,
        "source_path": str(path.resolve()),
        "original_samples": timing["original_samples"],
        "original_duration_s": timing["original_duration_s"],
        "estimated_sampling_rate_hz": timing[
            "estimated_sampling_rate_hz"
        ],
        "median_interval_s": timing["median_interval_s"],
        "bad_intervals": bad_intervals,
        "interval_count": interval_count,
        "clean_segment_count": len(segments),
        "valid_samples": used["samples"],
        "rejected_samples": int(len(timestamps) - used["samples"]),
        "samples_outside_clean_segments": int(np.count_nonzero(~covered)),
        "clean_duration_s": used["duration_s"],
        "clean_start_time_s": used["start_time_s"],
        "clean_end_time_s": used["end_time_s"],
        "clean_start_sample": used["start_sample"],
        "clean_end_sample": used["end_sample"],
        "resampled_samples": int(len(resampled)),
        "resampled_duration_s": float(
            len(resampled) / config.TARGET_SAMPLING_RATE
        ),
        "resampled_dtype": str(resampled.dtype),
        "resampled_sha256": _signal_sha256(resampled),
        "window_count": int(len(normalized)),
        "skipped_near_zero_windows": int(skipped_windows),
        "excluded_segments": excluded_segments,
    }

    return {
        "recording_id": path.stem,
        "windows": normalized,
        "report": report,
    }


def _prepare_paths(files, role):
    if files is None:
        raise AdaptationError(f"No {role} recordings were provided.")

    prepared = []
    seen_paths = set()
    seen_ids = set()

    for file_path in files:
        path = Path(file_path).expanduser().resolve()
        path_key = str(path).lower()

        if path_key in seen_paths:
            raise AdaptationError(
                f"Duplicate {role} recording path: {path.name}"
            )

        recording_id = path.stem.lower()

        if recording_id in seen_ids:
            raise AdaptationError(
                f"Duplicate {role} recording name: {path.stem}"
            )

        seen_paths.add(path_key)
        seen_ids.add(recording_id)
        prepared.append(path)

    if not prepared:
        raise AdaptationError(f"No {role} recordings were provided.")

    return prepared


def split_recordings_by_filename(
    files,
    calibration_fraction=0.30,
):
    """
    Deterministic recording-level split.

    See AUTOMATIC_SPLIT_LIMITATIONS. This never assigns windows from
    the same recording to both groups.
    """

    paths = _prepare_paths(files, "healthy")
    paths = sorted(paths, key=lambda path: str(path).lower())
    minimum = MIN_REFERENCE_RECORDINGS + MIN_CALIBRATION_RECORDINGS

    if len(paths) < minimum:
        raise AdaptationError(
            "Automatic recording-level splitting needs at least "
            f"{minimum} distinct healthy recordings: "
            f"{MIN_REFERENCE_RECORDINGS} for reference fitting and "
            f"{MIN_CALIBRATION_RECORDINGS} for threshold calibration. "
            f"Received {len(paths)}. A reference was not created from "
            "a single recording."
        )

    try:
        fraction = float(calibration_fraction)
    except (TypeError, ValueError) as exc:
        raise AdaptationError(
            "The calibration fraction must be a number between 0 and 1."
        ) from exc

    if not 0 < fraction < 1:
        raise AdaptationError(
            "The calibration fraction must be greater than 0 and "
            "less than 1."
        )

    calibration_count = int(round(len(paths) * fraction))
    calibration_count = min(
        max(calibration_count, MIN_CALIBRATION_RECORDINGS),
        len(paths) - MIN_REFERENCE_RECORDINGS,
    )

    reference_files = paths[:-calibration_count]
    calibration_files = paths[-calibration_count:]

    return reference_files, calibration_files


def _process_group(files, role):
    processed = []
    rejected = []

    for file_path in files:
        try:
            processed.append(process_healthy_recording(file_path))
        except AdaptationError as exc:
            rejected.append({
                "file_name": Path(file_path).name,
                "source_path": str(Path(file_path)),
                "role": role,
                "reason": str(exc),
            })

    return processed, rejected


def _reject_if_any(rejected, requested_count):
    if not rejected:
        return

    lines = [
        "Adaptation stopped because "
        f"{len(rejected)} of {requested_count} requested recordings "
        "were rejected. No healthy reference was fitted and no bundle "
        "was saved."
    ]

    for item in rejected:
        lines.append(f"- {item['file_name']}: {item['reason']}")

    raise AdaptationError("\n".join(lines), rejected=rejected)


def _fit_reference(reference_features):
    if len(reference_features) < config.FEATURE_DIMENSIONS:
        raise AdaptationError(
            "Reference fitting needs at least "
            f"{config.FEATURE_DIMENSIONS} healthy windows because the "
            f"CNN feature dimension is {config.FEATURE_DIMENSIONS}. "
            f"Received {len(reference_features)} windows. A covariance "
            "reference was not created from insufficient healthy data."
        )

    try:
        covariance = LedoitWolf().fit(reference_features)
    except Exception as exc:
        raise AdaptationError(
            "Ledoit-Wolf covariance fitting failed for these healthy "
            "features. No reference was saved."
        ) from exc

    healthy_mean = np.asarray(covariance.location_, dtype=np.float64)
    precision = np.asarray(covariance.precision_, dtype=np.float64)

    if healthy_mean.shape != (config.FEATURE_DIMENSIONS,):
        raise AdaptationError(
            "The healthy mean does not have one value per CNN feature."
        )

    if precision.shape != (
        config.FEATURE_DIMENSIONS,
        config.FEATURE_DIMENSIONS,
    ):
        raise AdaptationError(
            "The precision matrix does not match the CNN feature size."
        )

    if not np.isfinite(healthy_mean).all() or not np.isfinite(precision).all():
        raise AdaptationError(
            "The healthy reference contains non-finite values."
        )

    return healthy_mean, precision


def _calibration_threshold(scores, percentile):
    try:
        percentile_value = float(percentile)
    except (TypeError, ValueError) as exc:
        raise AdaptationError(
            "The threshold percentile must be a number from 0 to 100."
        ) from exc

    if not 0 <= percentile_value <= 100:
        raise AdaptationError(
            "The threshold percentile must be from 0 to 100. "
            f"Received {percentile}."
        )

    if abs(percentile_value - round(percentile_value)) > 1e-9:
        raise AdaptationError(
            "The threshold percentile must be a whole number from 0 to 100. "
            f"Received {percentile}."
        )

    percentile_value = int(round(percentile_value))

    if len(scores) < 1:
        raise AdaptationError(
            "Calibration produced no anomaly scores. No threshold was saved."
        )

    threshold = float(np.percentile(scores, percentile_value))
    false_alarm_rate = float(np.mean(scores > threshold))

    if not np.isfinite(threshold) or not np.isfinite(false_alarm_rate):
        raise AdaptationError(
            "The calibration threshold is not finite. No bundle was saved."
        )

    return threshold, false_alarm_rate, percentile_value


def _frozen_state_dict(model):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _build_bundle(
    checkpoint,
    model,
    healthy_mean,
    precision,
    threshold,
    percentile,
    false_alarm_rate,
    calibration_windows,
    reference_windows,
    motor_id,
    motor_name,
    operating_condition,
    reference_ids,
    calibration_ids,
    healthy_duration_s,
    source_recordings,
    split_method,
    split_limitations,
):
    model_config = dict(checkpoint.get("model_config") or {})

    if not model_config:
        model_config = {
            "input_length": int(config.WINDOW_SIZE),
            "classes": 2,
        }

    preprocessing = {
        "vibration_channel": VIBRATION_CHANNEL,
        "timestamp_source": "Y channel XIndex into X",
        "nominal_sampling_rate_hz": int(SRC_FS),
        "interval_tolerance": INTERVAL_TOLERANCE,
        "minimum_clean_duration_s": MIN_CLEAN_DURATION_S,
        "segment_policy": (
            "longest continuous segment within the interval tolerance; "
            "other segments and timing gaps are excluded"
        ),
        "uniform_reconstruction_hz": int(SRC_FS),
        "target_sampling_rate_hz": int(config.TARGET_SAMPLING_RATE),
        "polyphase_up": 3,
        "polyphase_down": 16,
        "window_size": int(config.WINDOW_SIZE),
        "window_overlap": float(config.WINDOW_OVERLAP),
        "window_step": int(config.WINDOW_STEP),
        "normalization": "per-window z-score",
        "near_zero_std_policy": "skip window and record the count",
        "feature_extractor": "Frozen original CWRU CNN",
        "covariance": "Ledoit-Wolf",
        "score": (
            "squared Mahalanobis distance using the precision matrix, "
            "matching predict_vibration.calculate_anomaly_scores"
        ),
        "recording_fault_fraction": float(
            config.RECORDING_FAULT_FRACTION
        ),
        "split_method": split_method,
        "split_limitations": split_limitations,
        "source_model_file": Path(config.SOURCE_MODEL_PATH).name,
        "saved_motor_folder": sanitize_filename(motor_id),
        "saved_condition_filename": sanitize_filename(
            operating_condition
        ),
    }

    bundle = {
        "bundle_name": (
            f"{motor_name} {operating_condition} healthy reference"
        ),
        "bundle_version": "1.0",
        "model_state_dict": _frozen_state_dict(model),
        "model_config": model_config,
        "healthy_mean": torch.tensor(healthy_mean, dtype=torch.float64),
        "precision": torch.tensor(precision, dtype=torch.float64),
        "threshold": float(threshold),
        "threshold_percentile": int(round(percentile)),
        "calibration_far": float(false_alarm_rate),
        "calibration_windows": int(calibration_windows),
        "reference_windows": int(reference_windows),
        "feature_dimensions": int(config.FEATURE_DIMENSIONS),
        "sampling_rate": int(config.TARGET_SAMPLING_RATE),
        "window_size": int(config.WINDOW_SIZE),
        "window_overlap": float(config.WINDOW_OVERLAP),
        "window_step": int(config.WINDOW_STEP),
        "normalization": "per-window z-score",
        "feature_extractor": "Frozen original CWRU CNN",
        "reference_dataset": (
            f"{motor_id} / {operating_condition} healthy recordings"
        ),
        "threshold_policy": (
            f"Fixed {int(percentile)}th percentile of Mahalanobis "
            "scores from independent healthy calibration recordings"
        ),
        "validation_note": (
            "Motor-specific healthy reference built with the frozen "
            "original CWRU CNN. This bundle does not replace "
            "data/models/paderborn_deployment_bundle.pth. Known failures "
            "of that frozen K002 reference on N09_M07_F10 and MFPT "
            "remain recorded experimental results. This bundle applies "
            "only to the named motor, operating condition, and healthy "
            "recordings."
        ),
        "motor_id": str(motor_id),
        "motor_name": str(motor_name),
        "operating_condition": str(operating_condition),
        "reference_recordings": list(reference_ids),
        "calibration_recordings": list(calibration_ids),
        "healthy_duration_s": float(healthy_duration_s),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_recordings": source_recordings,
        "preprocessing": preprocessing,
    }

    validate_prediction_bundle(bundle)

    return bundle


def validate_prediction_bundle(bundle):
    """Confirm the keys read by notebooks/predict_vibration.py."""

    required = (
        "model_state_dict",
        "healthy_mean",
        "precision",
        "threshold",
        "sampling_rate",
        "window_size",
        "window_step",
        "feature_dimensions",
    )

    missing = [key for key in required if key not in bundle]

    if missing:
        raise AdaptationError(
            "The deployment bundle is missing prediction keys: "
            + ", ".join(missing)
        )

    mean = bundle["healthy_mean"]
    precision = bundle["precision"]

    if not isinstance(mean, torch.Tensor) or not isinstance(
        precision, torch.Tensor
    ):
        raise AdaptationError(
            "healthy_mean and precision must be torch tensors so the "
            "existing prediction function can load them."
        )

    if tuple(mean.shape) != (config.FEATURE_DIMENSIONS,):
        raise AdaptationError("healthy_mean has the wrong shape.")

    if tuple(precision.shape) != (
        config.FEATURE_DIMENSIONS,
        config.FEATURE_DIMENSIONS,
    ):
        raise AdaptationError("precision has the wrong shape.")

    if int(bundle["feature_dimensions"]) != config.FEATURE_DIMENSIONS:
        raise AdaptationError("feature_dimensions is not 64.")

    if int(bundle["sampling_rate"]) != config.TARGET_SAMPLING_RATE:
        raise AdaptationError("sampling_rate is not 12000.")

    if int(bundle["window_size"]) != config.WINDOW_SIZE:
        raise AdaptationError("window_size is not 2048.")

    if int(bundle["window_step"]) != config.WINDOW_STEP:
        raise AdaptationError("window_step is not 1024.")

    probe = BearingCNN()

    try:
        probe.load_state_dict(bundle["model_state_dict"])
    except Exception as exc:
        raise AdaptationError(
            "The bundle CNN weights do not load into the original "
            "architecture."
        ) from exc


def _features_from_processed(model, processed):
    ordered = sorted(processed, key=lambda item: item["recording_id"])
    windows = np.concatenate(
        [item["windows"] for item in ordered],
        axis=0,
    )
    features = extract_features(model, windows)

    return ordered, features


def _require_text(value, label):
    text = str(value).strip() if value is not None else ""

    if not text:
        raise AdaptationError(f"{label} cannot be empty.")

    return text


def build_healthy_reference(
    reference_files,
    calibration_files=None,
    motor_id=None,
    motor_name=None,
    operating_condition=None,
    threshold_percentile=None,
    source_model_path=None,
    automatic_recording_split=False,
    calibration_fraction=0.30,
):
    """
    Build a frozen-CNN healthy reference for one motor and condition.

    Pass reference_files and calibration_files as two disjoint recording
    groups. Set automatic_recording_split=True only when calibration
    files are not supplied. That fallback is deterministic and is not
    an experimental reproduction. See AUTOMATIC_SPLIT_LIMITATIONS.
    """

    motor_id = _require_text(motor_id, "Motor ID")
    motor_name = _require_text(motor_name, "Motor name")
    operating_condition = _require_text(
        operating_condition,
        "Operating condition",
    )

    if threshold_percentile is None:
        threshold_percentile = config.DEFAULT_THRESHOLD_PERCENTILE

    if automatic_recording_split:
        if calibration_files:
            raise AdaptationError(
                "Pass either explicit calibration recordings or "
                "automatic recording-level splitting, not both."
            )

        reference_files, calibration_files = split_recordings_by_filename(
            reference_files,
            calibration_fraction=calibration_fraction,
        )
        split_method = "deterministic_filename"
        split_limitations = AUTOMATIC_SPLIT_LIMITATIONS
    else:
        if calibration_files is None:
            raise AdaptationError(
                "Calibration recordings are required. Automatic "
                "splitting is available only when requested explicitly, "
                "and it is not a substitute for the N09 K002-fit / "
                "K003-calibration assignment. No reference was created."
            )

        reference_files = _prepare_paths(
            reference_files,
            "reference-fitting",
        )
        calibration_files = _prepare_paths(
            calibration_files,
            "calibration",
        )
        split_method = "explicit_recording_groups"
        split_limitations = EXPLICIT_SPLIT_LIMITATIONS

    if len(reference_files) < MIN_REFERENCE_RECORDINGS:
        raise AdaptationError(
            "At least two separate healthy recordings are required to "
            f"fit the reference. Received {len(reference_files)}. "
            "A reference was not created from one recording."
        )

    if len(calibration_files) < MIN_CALIBRATION_RECORDINGS:
        raise AdaptationError(
            "At least one separate healthy recording is required to "
            "calibrate the threshold. No reference was created."
        )

    reference_keys = {str(path).lower() for path in reference_files}
    calibration_keys = {str(path).lower() for path in calibration_files}
    shared_paths = reference_keys & calibration_keys

    if shared_paths:
        raise AdaptationError(
            "A recording was assigned to both reference fitting and "
            "threshold calibration. Recordings must stay in one group."
        )

    reference_ids = {path.stem.lower() for path in reference_files}
    calibration_ids = {path.stem.lower() for path in calibration_files}

    if reference_ids & calibration_ids:
        raise AdaptationError(
            "The same recording name appears in both the reference "
            "group and the calibration group."
        )

    requested = list(reference_files) + list(calibration_files)
    reference_processed, reference_rejected = _process_group(
        reference_files,
        "reference-fitting",
    )
    calibration_processed, calibration_rejected = _process_group(
        calibration_files,
        "calibration",
    )
    rejected = reference_rejected + calibration_rejected
    _reject_if_any(rejected, len(requested))

    if len(reference_processed) < MIN_REFERENCE_RECORDINGS:
        raise AdaptationError(
            "Fewer than two reference recordings remained after "
            "validation. No reference was created."
        )

    if len(calibration_processed) < MIN_CALIBRATION_RECORDINGS:
        raise AdaptationError(
            "No calibration recording remained after validation. "
            "No threshold was created."
        )

    try:
        model, checkpoint = load_frozen_cnn(source_model_path)
        reference_processed, reference_features = _features_from_processed(
            model,
            reference_processed,
        )
        calibration_processed, calibration_features = (
            _features_from_processed(model, calibration_processed)
        )
        healthy_mean, precision = _fit_reference(reference_features)
        scores = mahalanobis_scores(
            calibration_features,
            healthy_mean,
            precision,
        )
        threshold, false_alarm_rate, percentile = _calibration_threshold(
            scores,
            threshold_percentile,
        )
    except AdaptationError:
        raise
    except Exception as exc:
        raise AdaptationError(
            "Healthy-reference adaptation failed before a bundle could "
            f"be created: {exc}"
        ) from exc

    source_recordings = []

    for role, processed in (
        ("reference-fitting", reference_processed),
        ("calibration", calibration_processed),
    ):
        for item in processed:
            report = dict(item["report"])
            report["role"] = role
            source_recordings.append(report)

    reference_names = [
        item["recording_id"] for item in reference_processed
    ]
    calibration_names = [
        item["recording_id"] for item in calibration_processed
    ]
    healthy_duration_s = float(sum(
        item["report"]["clean_duration_s"]
        for item in reference_processed + calibration_processed
    ))

    bundle = _build_bundle(
        checkpoint=checkpoint,
        model=model,
        healthy_mean=healthy_mean,
        precision=precision,
        threshold=threshold,
        percentile=percentile,
        false_alarm_rate=false_alarm_rate,
        calibration_windows=len(calibration_features),
        reference_windows=len(reference_features),
        motor_id=motor_id,
        motor_name=motor_name,
        operating_condition=operating_condition,
        reference_ids=reference_names,
        calibration_ids=calibration_names,
        healthy_duration_s=healthy_duration_s,
        source_recordings=source_recordings,
        split_method=split_method,
        split_limitations=split_limitations,
    )

    return {
        "bundle": bundle,
        "motor_id": motor_id,
        "motor_name": motor_name,
        "operating_condition": operating_condition,
        "reference_recordings": reference_names,
        "calibration_recordings": calibration_names,
        "reference_windows": int(len(reference_features)),
        "calibration_windows": int(len(calibration_features)),
        "healthy_duration_s": healthy_duration_s,
        "threshold": float(threshold),
        "threshold_percentile": int(round(percentile)),
        "calibration_far": float(false_alarm_rate),
        "feature_dimensions": int(config.FEATURE_DIMENSIONS),
        "rejected_recordings": [],
        "source_recordings": source_recordings,
        "split_method": split_method,
        "split_limitations": split_limitations,
    }


def _protected_research_paths():
    return {
        config.SOURCE_MODEL_PATH.resolve(),
        config.DEFAULT_BUNDLE_PATH.resolve(),
        config.HEALTHY_REFERENCE_PATH.resolve(),
    }


def save_healthy_bundle(bundle, overwrite=False):
    """
    Save a motor bundle under data/app/bundles/<motor_id>/<condition>.pth.

    Existing files are left unchanged unless overwrite is explicitly True.
    Research model files cannot be overwritten.
    """

    if not isinstance(bundle, dict):
        raise AdaptationError("The bundle to save is not a dictionary.")

    validate_prediction_bundle(bundle)

    motor_id = _require_text(bundle.get("motor_id"), "Motor ID")
    operating_condition = _require_text(
        bundle.get("operating_condition"),
        "Operating condition",
    )
    path = bundle_output_path(motor_id, operating_condition)

    if path.resolve() in _protected_research_paths():
        raise AdaptationError(
            "Refusing to overwrite a research model or the original "
            "deployment bundle."
        )

    if path.exists() and not overwrite:
        raise AdaptationError(
            f"A bundle already exists at {path}. It was not overwritten."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    try:
        torch.save(bundle, temporary)
        os.replace(temporary, path)
    except Exception as exc:
        if temporary.exists():
            temporary.unlink()
        raise AdaptationError(
            f"The bundle could not be saved to {path}."
        ) from exc

    return path
