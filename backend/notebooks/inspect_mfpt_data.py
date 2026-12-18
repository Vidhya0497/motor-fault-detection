
from pathlib import Path
import numpy as np
import scipy.io as sio
import pandas as pd

DATA_DIR = Path("data/mfpt/raw")


def get_scalar(value):
    """Safely extract numeric or text scalar values."""
    value = np.asarray(value).squeeze()
    return float(value)


def inspect_file(file_path):

    data = sio.loadmat(file_path)
    bearing = data["bearing"][0, 0]

    signal = np.asarray(
        bearing["gs"], dtype=np.float64
    ).flatten()

    sampling_rate = get_scalar(bearing["sr"])
    load = str(np.asarray(bearing["load"]).squeeze())
    shaft_rate = get_scalar(bearing["rate"])

    duration = len(signal) / sampling_rate

    return {
        "file": file_path.name,
        "sampling_rate": sampling_rate,
        "samples": len(signal),
        "duration_s": duration,
        "load": load,
        "shaft_rate": shaft_rate,
        "signal_mean": np.mean(signal),
        "signal_std": np.std(signal),
        "signal_min": np.min(signal),
        "signal_max": np.max(signal),
        "finite": bool(np.isfinite(signal).all())
    }


def main():

    files = sorted(DATA_DIR.rglob("*.mat"))

    print("=" * 70)
    print("MFPT DATASET SUMMARY")
    print("=" * 70)

    results = []

    for file_path in files:

        try:
            result = inspect_file(file_path)
            results.append(result)

            print(
                f"{result['file']:35s} "
                f"SR={result['sampling_rate']:8.0f} Hz  "
                f"Samples={result['samples']:9,d}  "
                f"Duration={result['duration_s']:.3f}s"
            )

        except Exception as error:
            print(f"ERROR: {file_path.name}: {error}")

    if results:

        df = pd.DataFrame(results)

        print("\n" + "=" * 70)
        print("SAMPLING FREQUENCY COUNTS")
        print("=" * 70)
        print(df["sampling_rate"].value_counts().sort_index())

        print("\n" + "=" * 70)
        print("TOTAL RECORDINGS:", len(df))
        print("ALL SIGNALS FINITE:", df["finite"].all())
        print("SAMPLING RATES:", sorted(df["sampling_rate"].unique()))
        print("DURATION RANGE:",
              df["duration_s"].min(),
              "to",
              df["duration_s"].max())

        output_dir = Path("data/mfpt/processed")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "mfpt_inspection_summary.csv"
        df.to_csv(output_file, index=False)

        print("\nInspection summary saved:", output_file)


if __name__ == "__main__":
    main()
