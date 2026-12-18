
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MANIFEST_PATH = Path(
    "data/mfpt/processed/resampled_12k/mfpt_resampled_manifest.csv"
)

OUTPUT_DIR = Path("data/mfpt/processed/evaluation")

SAMPLING_RATE = 12000
WINDOW_SIZE = 2048
OVERLAP = 0.50

STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

def main():

    manifest = pd.read_csv(MANIFEST_PATH)

    print("=" * 70)
    print("MFPT EVALUATION WINDOW GENERATION")
    print("=" * 70)

    print("Input recordings:", len(manifest))
    print("Sampling rate:", SAMPLING_RATE)
    print("Window size:", WINDOW_SIZE)
    print("Overlap:", OVERLAP * 100, "%")

    all_windows = []
    all_metadata = []

    window_id = 0

    # --------------------------------------------------
    # PROCESS EACH RECORDING
    # --------------------------------------------------

    for _, row in manifest.iterrows():

        signal_path = Path(row["output_file"])

        signal = np.load(signal_path).astype(np.float32)

        recording_id = row["recording_id"]
        category = row["category"]
        label = int(row["label"])

        recording_windows = 0

        for start in range(
            0,
            len(signal) - WINDOW_SIZE + 1,
            STEP_SIZE
        ):

            end = start + WINDOW_SIZE

            window = signal[start:end].astype(np.float64)

            # Per-window z-score normalization
            mean = np.mean(window)
            std = np.std(window)

            if std < 1e-8:
                continue

            normalized = (window - mean) / std

            if not np.isfinite(normalized).all():
                continue

            all_windows.append(normalized.astype(np.float32))

            all_metadata.append({
                "window_id": window_id,
                "recording_id": recording_id,
                "domain": "MFPT",
                "condition": category,
                "label": label,
                "start_sample": start,
                "end_sample": end,
                "start_time_s": start / SAMPLING_RATE,
                "end_time_s": end / SAMPLING_RATE
            })

            window_id += 1
            recording_windows += 1

        print(
            f"{recording_id:35s} "
            f"label={label} "
            f"windows={recording_windows}"
        )

    # --------------------------------------------------
    # CREATE ARRAYS AND METADATA
    # --------------------------------------------------

    X_signal = np.stack(all_windows).astype(np.float32)

    metadata = pd.DataFrame(all_metadata)

    y = metadata["label"].to_numpy(dtype=np.int64)

    # --------------------------------------------------
    # SAVE DATASET
    # --------------------------------------------------

    npz_path = OUTPUT_DIR / "mfpt_evaluation_windows.npz"

    np.savez_compressed(
        npz_path,
        X_signal=X_signal,
        y=y
    )

    metadata_path = OUTPUT_DIR / "mfpt_evaluation_metadata.csv"

    metadata.to_csv(metadata_path, index=False)

    # --------------------------------------------------
    # VALIDATION AND SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("WINDOW DATASET SUMMARY")
    print("=" * 70)

    print("Window array shape:", X_signal.shape)
    print("Label array shape:", y.shape)
    print("Total windows:", len(y))

    print("\nLabel counts:")
    print(metadata["label"].value_counts().sort_index())

    print("\nCategory counts:")
    print(
        metadata.groupby(
            ["condition", "label"]
        ).size()
    )

    print("\nUnique recordings:", metadata["recording_id"].nunique())

    print("All values finite:", np.isfinite(X_signal).all())

    print(
        "Mean window standard deviation:",
        np.std(X_signal, axis=1).mean()
    )

    print("\nSaved files:")
    print(npz_path)
    print(metadata_path)

    print("\nWindow generation completed.")


if __name__ == "__main__":
    main()
