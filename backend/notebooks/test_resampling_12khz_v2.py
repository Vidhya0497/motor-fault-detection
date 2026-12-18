
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt

from scipy.signal import resample_poly, welch

SOURCE_FS = 64000
TARGET_FS = 12000

SEGMENT_FILE = "data/paderborn/processed/all_clean_segments.csv"
RAW_FOLDER = "data/paderborn/raw"
OUTPUT_FOLDER = "data/paderborn/processed/resampling_test_v2"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

segments = pd.read_csv(SEGMENT_FILE)

eligible = segments[segments["duration_s"] >= 2.0]

selected = (
    eligible.sort_values("duration_s")
    .groupby("condition")
    .tail(1)
)

print("IMPROVED 12 kHz RESAMPLING TEST")
print("=" * 65)

for _, row in selected.iterrows():

    condition = row["condition"]
    filename = row["file"]

    matches = glob.glob(
        os.path.join(RAW_FOLDER, condition, condition, filename)
    )

    if len(matches) != 1:
        raise FileNotFoundError(filename)

    mat = sio.loadmat(matches[0], simplify_cells=True)

    main_key = next(
        key for key in mat if not key.startswith("__")
    )
    main = mat[main_key]

    channel = next(
        ch for ch in main["Y"]
        if ch["Name"] == "vibration_1"
    )

    signal = np.asarray(
        channel["Data"], dtype=np.float64
    ).flatten()

    x_index = int(channel["XIndex"])

    timestamps = np.asarray(
        main["X"][x_index - 1]["Data"],
        dtype=np.float64
    ).flatten()

    if len(signal) != len(timestamps):
        raise ValueError("Signal/time length mismatch")

    start_time = float(row["start_time_s"])
    end_time = float(row["end_time_s"])

    mask = (
        (timestamps >= start_time) &
        (timestamps <= end_time)
    )

    t_clean = timestamps[mask]
    x_clean = signal[mask]

    if len(t_clean) < 2 or not np.all(np.diff(t_clean) > 0):
        raise ValueError("Invalid timestamp sequence")

    # Construct a uniform 64 kHz grid.
    duration = t_clean[-1] - t_clean[0]

    n_source = int(np.floor(duration * SOURCE_FS + 1e-8))

    uniform_time = (
        t_clean[0] +
        np.arange(n_source) / SOURCE_FS
    )

    # Reconstruct signal using its actual timestamps.
    uniform_signal = np.interp(
        uniform_time,
        t_clean,
        x_clean
    )

    # 64 kHz -> 12 kHz = 3/16.
    # resample_poly applies an anti-aliasing FIR filter.
    resampled = resample_poly(
        uniform_signal,
        up=3,
        down=16
    )

    expected_samples = int(np.ceil(n_source * 3 / 16))

    if len(resampled) != expected_samples:
        raise ValueError("Unexpected output sample count")

    if not np.all(np.isfinite(resampled)):
        raise ValueError("Invalid values after resampling")

    output_time = (
        t_clean[0] +
        np.arange(len(resampled)) / TARGET_FS
    )

    print("\nCONDITION:", condition)
    print("FILE:", filename)
    print("Uniform 64 kHz samples:", len(uniform_signal))
    print("Final 12 kHz samples:", len(resampled))
    print("Expected output samples:", expected_samples)
    print("Output duration:", len(resampled) / TARGET_FS)
    print("Minimum:", np.min(resampled))
    print("Maximum:", np.max(resampled))
    print("Standard deviation:", np.std(resampled))
    print("NaN:", np.isnan(resampled).sum())
    print("Infinite:", np.isinf(resampled).sum())

    # Compare waveform for first 50 milliseconds.
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].plot(
        uniform_time[:int(0.05 * SOURCE_FS)] - uniform_time[0],
        uniform_signal[:int(0.05 * SOURCE_FS)],
        linewidth=0.6
    )
    axes[0].set_title(condition + " - Uniform 64 kHz signal")

    axes[1].plot(
        output_time[:int(0.05 * TARGET_FS)] - output_time[0],
        resampled[:int(0.05 * TARGET_FS)],
        linewidth=0.8
    )
    axes[1].set_title(condition + " - Filtered 12 kHz signal")

    # Compare frequency spectra.
    f1, p1 = welch(
        uniform_signal,
        fs=SOURCE_FS,
        nperseg=8192
    )

    f2, p2 = welch(
        resampled,
        fs=TARGET_FS,
        nperseg=4096
    )

    axes[2].plot(f1, 10 * np.log10(p1 + 1e-15),
                 label="64 kHz")
    axes[2].plot(f2, 10 * np.log10(p2 + 1e-15),
                 label="12 kHz")

    axes[2].set_xlim(0, 10000)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("PSD (dB/Hz)")
    axes[2].set_title("Frequency spectrum comparison")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    for ax in axes[:2]:
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    plot_path = os.path.join(
        OUTPUT_FOLDER,
        condition + "_resampling_v2.png"
    )

    plt.savefig(plot_path, dpi=150)
    plt.close()

    np.savez_compressed(
        os.path.join(
            OUTPUT_FOLDER,
            condition + "_resampled_v2.npz"
        ),
        signal=resampled,
        sampling_rate=TARGET_FS,
        condition=condition,
        original_file=filename
    )

    print("Saved:", plot_path)

print("\nIMPROVED RESAMPLING TEST COMPLETED")
