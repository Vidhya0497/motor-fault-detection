
import numpy as np
from scipy.signal import resample_poly

SRC_FS = 64000
TARGET_FS = 12000


def to_uniform_64k(t, x):
    """
    Reconstruct a uniform 64 kHz signal using actual timestamps.
    """

    t = np.asarray(t, dtype=np.float64).flatten()
    x = np.asarray(x, dtype=np.float64).flatten()

    if len(t) != len(x):
        raise ValueError("Timestamp and signal lengths differ.")

    if len(t) < 2:
        raise ValueError("At least two samples are required.")

    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)):
        raise ValueError("Input contains invalid values.")

    if not np.all(np.diff(t) > 0):
        raise ValueError("Timestamps must be strictly increasing.")

    duration = t[-1] - t[0]

    n = int(np.floor(duration * SRC_FS + 1e-8))

    if n < 2:
        raise ValueError("Segment is too short.")

    uniform_time = t[0] + np.arange(n) / SRC_FS

    uniform_signal = np.interp(
        uniform_time,
        t,
        x
    )

    return uniform_signal


def to_12k(t, x):
    """
    Reconstruct at 64 kHz and resample to 12 kHz.
    Uses polyphase filtering for anti-aliasing.
    """

    signal_64k = to_uniform_64k(t, x)

    signal_12k = resample_poly(
        signal_64k,
        up=3,
        down=16
    )

    if not np.all(np.isfinite(signal_12k)):
        raise ValueError("Invalid values after resampling.")

    return signal_12k
