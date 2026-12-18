
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


TARGET_FS = 12000
WINDOW_SIZE = 2048
OVERLAP = 0.5
STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))


class ExternalPreprocessingError(ValueError):
    """Raised when an external vibration signal cannot be preprocessed."""


def preprocess_external_signal(
    signal,
    original_sampling_rate: float,
) -> dict:
    """
    Resample an external vibration signal to 12 kHz,
    create 2048-sample windows with 50% overlap,
    and apply per-window z-score normalization.
    """

    try:
        sampling_rate = float(original_sampling_rate)
    except (TypeError, ValueError):
        raise ExternalPreprocessingError(
            "Sampling rate must be a valid number."
        )

    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ExternalPreprocessingError(
            "Sampling rate must be positive and finite."
        )

    if sampling_rate > TARGET_FS:
        raise ExternalPreprocessingError(
            "Sampling rates above 12,000 Hz are not supported."
        )

    try:
        signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ExternalPreprocessingError(
            "Signal must contain numeric samples."
        ) from exc

    if signal.size == 0:
        raise ExternalPreprocessingError("Signal is empty.")

    if not np.all(np.isfinite(signal)):
        raise ExternalPreprocessingError(
            "Signal contains NaN or infinite values."
        )

    # Resample only when the original rate differs from 12 kHz.
    if not np.isclose(sampling_rate, TARGET_FS):
        ratio = Fraction(TARGET_FS / sampling_rate).limit_denominator(10000)
        resampled = resample_poly(
            signal,
            up=ratio.numerator,
            down=ratio.denominator,
        )
    else:
        resampled = signal.copy()

    if resampled.size < WINDOW_SIZE:
        raise ExternalPreprocessingError(
            f"Signal is too short. At least {WINDOW_SIZE} samples "
            "are required after resampling."
        )

    # Create overlapping windows.
    windows = np.lib.stride_tricks.sliding_window_view(
        resampled,
        WINDOW_SIZE,
    )[::STEP_SIZE].copy()

    # Per-window z-score normalization.
    means = np.mean(windows, axis=1, keepdims=True)
    stds = np.std(windows, axis=1, keepdims=True)

    if np.any(stds <= 1e-12):
        raise ExternalPreprocessingError(
            "One or more windows have near-zero variation."
        )

    normalized_windows = (windows - means) / stds

    return {
        "original_sampling_rate": sampling_rate,
        "target_sampling_rate": TARGET_FS,
        "original_sample_count": int(signal.size),
        "resampled_sample_count": int(resampled.size),
        "number_of_windows": int(normalized_windows.shape[0]),
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "windows": normalized_windows.astype(np.float32),
    }
