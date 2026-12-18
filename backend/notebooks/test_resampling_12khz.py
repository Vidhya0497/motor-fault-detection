
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt

SOURCE_FS = 64000
TARGET_FS = 12000

SEGMENT_FILE = "data/paderborn/processed/all_clean_segments.csv"
RAW_FOLDER = "data/paderborn/raw"
OUTPUT_FOLDER = "data/paderborn/processed/resampling_test"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load all identified clean segments.
segments = pd.read_csv(SEGMENT_FILE)

# Keep segments of at least 2 seconds.
eligible = segments[segments["duration_s"] >= 2.0].copy()

# Select the longest eligible segment from each condition.
selected = (
    eligible.sort_values("duration_s")
    .groupby("condition")
    .tail(1)
)

print("12 kHz RESAMPLING PILOT")
print("=" * 65)

for _, row in selected.iterrows():

    filename = row["file"]
    condition = row["condition"]

    matches = glob.glob(
        os.path.join(RAW_FOLDER, condition, condition, filename)
    )

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Could not uniquely locate {filename}: {matches}"
        )

    file_path = matches[0]

    print("\nCondition:", condition)
    print("File:", filename)

    # Load MATLAB recording.
    mat = sio.loadmat(file_path, simplify_cells=True)

    main_key = next(
        key for key in mat if not key.startswith("__")
    )
    main = mat[main_key]

    # Find vibration_1 channel.
    channel = next(
        ch for ch in main["Y"]
        if ch["Name"] == "vibration_1"
    )

    # Extract vibration signal.
    if "Data" not in channel:
        raise KeyError(
            f"Vibration channel keys are: {list(channel.keys())}"
        )

    signal = np.asarray(
        channel["Data"], dtype=np.float64
    ).flatten()

    # Extract the actual time axis linked to vibration_1.
    x_index = int(channel["XIndex"])

    timestamps = np.asarray(
        main["X"][x_index - 1]["Data"],
        dtype=np.float64
    ).flatten()

    if len(signal) != len(timestamps):
        raise ValueError(
            f"Signal/time length mismatch: "
            f"{len(signal)} vs {len(timestamps)}"
        )

    # Select the clean segment identified in the earlier audit.
    start_time = float(row["start_time_s"])
    end_time = float(row["end_time_s"])

    mask = (
        (timestamps >= start_time) &
        (timestamps <= end_time)
    )

    t_clean = timestamps[mask]
    x_clean = signal[mask]

    if len(t_clean) < 2:
        raise ValueError("Selected segment has too few samples.")

    if not np.all(np.diff(t_clean) > 0):
        raise ValueError("Timestamps are not strictly increasing.")

    # Create a uniform 12 kHz time grid.
    target_time = np.arange(
        t_clean[0],
        t_clean[-1],
        1.0 / TARGET_FS
    )

    # Interpolate using the actual recorded timestamps.
    resampled = np.interp(
        target_time,
        t_clean,
        x_clean
    )

    # Basic quality checks.
    duration = target_time[-1] - target_time[0]

    print("Original samples:", len(x_clean))
    print("Resampled samples:", len(resampled))
    print("Original segment duration:",
          round(t_clean[-1] - t_clean[0], 5), "seconds")
    print("Resampled duration:",
          round(duration, 5), "seconds")
    print("Resampled sampling rate:", TARGET_FS, "Hz")
    print("Resampled minimum:", np.min(resampled))
    print("Resampled maximum:", np.max(resampled))
    print("Resampled standard deviation:", np.std(resampled))
    print("NaN values:", np.isnan(resampled).sum())
    print("Infinite values:", np.isinf(resampled).sum())

    if not np.all(np.isfinite(resampled)):
        raise ValueError("Invalid values found after resampling.")

    # Plot a short waveform comparison.
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    # Display first 0.05 seconds only.
    plot_duration = 0.05

    original_mask = (
        t_clean - t_clean[0] <= plot_duration
    )
    resampled_mask = (
        target_time - target_time[0] <= plot_duration
    )

    axes[0].plot(
        t_clean[original_mask] - t_clean[0],
        x_clean[original_mask],
        linewidth=0.6
    )
    axes[0].set_title(
        f"{condition}: Original vibration signal"
    )
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlabel("Time (seconds)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        target_time[resampled_mask] - target_time[0],
        resampled[resampled_mask],
        linewidth=0.8
    )
    axes[1].set_title(
        f"{condition}: Resampled vibration signal (12 kHz)"
    )
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    plot_path = os.path.join(
        OUTPUT_FOLDER,
        f"{condition}_resampling_comparison.png"
    )

    plt.savefig(plot_path, dpi=150)
    plt.close()

    # Save pilot signal for further inspection.
    np.savez_compressed(
        os.path.join(
            OUTPUT_FOLDER,
            f"{condition}_resampled.npz"
        ),
        signal=resampled,
        sampling_rate=TARGET_FS,
        condition=condition,
        original_file=filename,
        start_time=start_time,
        end_time=end_time
    )

    print("Saved plot:", plot_path)
    print("PILOT PASSED BASIC CHECKS")

print("\nRESAMPLING PILOT COMPLETED")
