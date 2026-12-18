
import re
from pathlib import Path

import numpy as np
import pandas as pd


class ExternalDataError(ValueError):
    """Raised when an external vibration file cannot be processed."""


def read_external_csv(
    file_path: str | Path,
    signal_column: str,
    sampling_rate: float,
    skiprows: int = 0,
) -> dict:
    """
    Read one selected vibration channel from an external CSV file.

    Does not resample, normalize, or modify the signal.
    """

    path = Path(file_path)

    if not path.is_file():
        raise ExternalDataError(f"File not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ExternalDataError("Only CSV files are supported currently.")

    try:
        sampling_rate = float(sampling_rate)
    except (TypeError, ValueError):
        raise ExternalDataError("Sampling rate must be a valid number.")

    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ExternalDataError(
            "Sampling rate must be positive and finite."
        )

    if sampling_rate > 12000:
        raise ExternalDataError(
            "Sampling rates above 12,000 Hz are not supported."
        )

    if not isinstance(skiprows, int) or skiprows < 0:
        raise ExternalDataError(
            "skiprows must be a non-negative integer."
        )

    if not isinstance(signal_column, str) or not signal_column.strip():
        raise ExternalDataError("Please provide a signal column name.")

    try:
        df = pd.read_csv(path, skiprows=skiprows)
    except Exception as exc:
        raise ExternalDataError(
            f"Could not read CSV file: {exc}"
        ) from exc

    if signal_column not in df.columns:
        available = ", ".join(map(str, df.columns))
        raise ExternalDataError(
            f"Column '{signal_column}' not found. "
            f"Available columns: {available}"
        )

    try:
        signal = pd.to_numeric(
            df[signal_column],
            errors="raise",
        ).to_numpy(dtype=np.float64)

    except (TypeError, ValueError) as exc:
        raise ExternalDataError(
            f"Selected column '{signal_column}' contains non-numeric data."
        ) from exc

    if signal.size == 0:
        raise ExternalDataError(
            "Selected signal column is empty."
        )

    if not np.all(np.isfinite(signal)):
        raise ExternalDataError(
            "Selected signal contains missing or infinite values."
        )

    duration = signal.size / sampling_rate

    return {
        "filename": path.name,
        "signal_column": signal_column,
        "sampling_rate": sampling_rate,
        "sample_count": int(signal.size),
        "duration_seconds": float(duration),
        "signal": signal,
    }


def safe_external_upload_name(file_name: str) -> str:
    """
    Sanitize and validate an uploaded external CSV filename.

    Only CSV files are accepted.
    """

    name = (
        str(file_name or "")
        .replace("\\", "/")
        .rsplit("/", 1)[-1]
    )

    name = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        name,
    ).strip("._")

    if not name:
        raise ExternalDataError(
            "Uploaded filename is empty or unsafe."
        )

    if not name.lower().endswith(".csv"):
        raise ExternalDataError(
            "External upload must have a .csv extension."
        )

    return name[:180]
