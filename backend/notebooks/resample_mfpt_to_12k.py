
from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample_poly


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RAW_DIR = Path("data/mfpt/raw")
OUTPUT_DIR = Path("data/mfpt/processed/resampled_12k")

TARGET_SR = 12000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# IDENTIFY RECORDING CATEGORY
# --------------------------------------------------

def identify_category(filename):

    name = filename.lower()

    if name.startswith("baseline"):
        return "healthy_baseline", 0

    elif name.startswith("outerracefault_vload"):
        return "outer_race_variable_load", 1

    elif name.startswith("outerracefault"):
        return "outer_race_constant_load", 1

    elif name.startswith("innerracefault"):
        return "inner_race_variable_load", 1

    else:
        raise ValueError(f"Unknown recording category: {filename}")


# --------------------------------------------------
# PROCESS ONE MATLAB RECORDING
# --------------------------------------------------

def process_recording(file_path):

    data = sio.loadmat(file_path)
    bearing = data["bearing"][0, 0]

    # Original vibration signal
    signal = np.asarray(
        bearing["gs"], dtype=np.float64
    ).flatten()

    # Original metadata
    original_sr = int(
        np.asarray(bearing["sr"]).squeeze()
    )

    load_value = str(
        np.asarray(bearing["load"]).squeeze()
    )

    shaft_rate = float(
        np.asarray(bearing["rate"]).squeeze()
    )

    # Identify fault category and binary label
    category, label = identify_category(file_path.name)

    # Validate signal
    if not np.isfinite(signal).all():
        raise ValueError("Signal contains NaN or infinite values")

    # Calculate exact rational resampling ratio
    ratio = Fraction(TARGET_SR, original_sr)

    up = ratio.numerator
    down = ratio.denominator

    # Resample with anti-alias filtering
    resampled = resample_poly(
        signal,
        up=up,
        down=down
    ).astype(np.float32)

    # Duration validation
    original_duration = len(signal) / original_sr
    resampled_duration = len(resampled) / TARGET_SR

    expected_samples = round(
        original_duration * TARGET_SR
    )

    if len(resampled) != expected_samples:
        raise ValueError(
            f"Unexpected output length: {len(resampled)} "
            f"(expected {expected_samples})"
        )

    if not np.isfinite(resampled).all():
        raise ValueError("Resampled signal contains invalid values")

    # Save resampled signal
    output_name = file_path.stem + "_12k.npy"
    output_path = OUTPUT_DIR / output_name

    np.save(output_path, resampled)

    return {
        "recording_id": file_path.stem,
        "file": file_path.name,
        "category": category,
        "label": label,
        "original_sampling_rate": original_sr,
        "target_sampling_rate": TARGET_SR,
        "original_samples": len(signal),
        "resampled_samples": len(resampled),
        "original_duration_s": original_duration,
        "resampled_duration_s": resampled_duration,
        "resample_up": up,
        "resample_down": down,
        "load": load_value,
        "shaft_rate": shaft_rate,
        "output_file": str(output_path),
        "finite": bool(np.isfinite(resampled).all())
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    files = sorted(RAW_DIR.rglob("*.mat"))

    print("=" * 70)
    print("MFPT RESAMPLING TO 12 kHz")
    print("=" * 70)

    print("Input recordings:", len(files))
    print("Target sampling rate:", TARGET_SR, "Hz")

    results = []
    errors = []

    for file_path in files:

        try:

            result = process_recording(file_path)
            results.append(result)

            print(
                f"{result['recording_id']:35s} "
                f"{result['original_sampling_rate']:8d} Hz -> "
                f"{result['target_sampling_rate']:5d} Hz | "
                f"{result['resampled_samples']:8,d} samples"
            )

        except Exception as error:

            errors.append({
                "file": file_path.name,
                "error": str(error)
            })

            print(f"ERROR: {file_path.name}: {error}")

    # Save manifest
    if results:

        manifest = pd.DataFrame(results)

        manifest_path = OUTPUT_DIR / "mfpt_resampled_manifest.csv"
        manifest.to_csv(manifest_path, index=False)

        print("\n" + "=" * 70)
        print("RESAMPLING SUMMARY")
        print("=" * 70)

        print("Successful recordings:", len(results))
        print("Failed recordings:", len(errors))

        print("\nCategory counts:")
        print(manifest["category"].value_counts())

        print("\nOutput sampling rates:")
        print(manifest["target_sampling_rate"].value_counts())

        print("\nAll output signals finite:",
              manifest["finite"].all())

        print("\nTotal resampled samples:",
              manifest["resampled_samples"].sum())

        print("\nManifest saved:", manifest_path)

    if errors:

        error_path = OUTPUT_DIR / "mfpt_resampling_errors.csv"

        pd.DataFrame(errors).to_csv(error_path, index=False)

        print("\nErrors saved:", error_path)

    print("\nResampling completed.")


if __name__ == "__main__":
    main()
