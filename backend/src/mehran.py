from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly


MEHRAN_SAMPLING_RATE = 10_000
TARGET_SAMPLING_RATE = 12_000

AVAILABLE_CHANNELS = {
    "X": "X-axis",
    "Y": "Y-axis",
    "Z": "Z-axis",
}


class MehranDataError(ValueError):
    """Raised when a Mehran CSV recording cannot be prepared."""


def prepare_mehran_csv(
    file_path: str | Path,
    channel: str = "Z",
) -> dict[str, Any]:
    """
    Read one Mehran triaxial CSV recording and prepare one axis.

    The paper documents a 10 kHz acquisition rate. CSV timestamps
    have only whole-second precision and are not used for timing.

    The selected axis is resampled from 10 kHz to 12 kHz using
    polyphase anti-alias filtering.
    """

    path = Path(file_path)

    if not path.is_file():
        raise MehranDataError(f"CSV file not found: {path}")

    selected_channel = channel.strip().upper()

    if selected_channel not in AVAILABLE_CHANNELS:
        raise MehranDataError(
            "Channel must be one of: X, Y, or Z."
        )

    column_name = AVAILABLE_CHANNELS[selected_channel]
    values: list[float] = []

    try:
        with path.open(
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            reader = csv.DictReader(handle)

            if not reader.fieldnames:
                raise MehranDataError("CSV header is missing.")

            normalized_headers = {
                name.strip(): name for name in reader.fieldnames
                if name is not None
            }

            if column_name not in normalized_headers:
                raise MehranDataError(
                    f"Required column '{column_name}' is missing."
                )

            actual_column = normalized_headers[column_name]

            for row_number, row in enumerate(reader, start=2):
                raw_value = row.get(actual_column)

                try:
                    value = float(raw_value)
                except (TypeError, ValueError) as exc:
                    raise MehranDataError(
                        f"Invalid {column_name} value at CSV row "
                        f"{row_number}."
                    ) from exc

                if not np.isfinite(value):
                    raise MehranDataError(
                        f"Non-finite {column_name} value at CSV row "
                        f"{row_number}."
                    )

                values.append(value)

    except UnicodeDecodeError as exc:
        raise MehranDataError(
            "CSV encoding could not be read."
        ) from exc

    signal_10k = np.asarray(values, dtype=np.float64)

    if signal_10k.size < 2048:
        raise MehranDataError(
            "Recording is too short for the model's 2048-sample window."
        )

    signal_12k = resample_poly(
        signal_10k,
        up=6,
        down=5,
    )

    if not np.isfinite(signal_12k).all():
        raise MehranDataError(
            "Resampling produced invalid signal values."
        )

    return {
        "signal": signal_12k,
        "channel": selected_channel,
        "original_sampling_rate": TARGET_SAMPLING_RATE,
        "documented_original_sampling_rate": MEHRAN_SAMPLING_RATE,
        "original_samples": int(signal_10k.size),
        "resampled_samples": int(signal_12k.size),
        "duration_seconds": float(
            signal_10k.size / MEHRAN_SAMPLING_RATE
        ),
        "sampling_rate_source": (
            "10 kHz as documented in the Mehran dataset paper; "
            "not independently verified from CSV timestamps."
        ),
        "timestamp_limitation": (
            "CSV timestamps have whole-second precision and were "
            "not used to reconstruct sample timing."
        ),
    }
