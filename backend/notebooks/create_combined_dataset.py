
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

CWRU_MANIFEST = (
    PROJECT / "data/cwru/processed/cwru_manifest.csv"
)

PADERBORN_MANIFEST = (
    PROJECT /
    "data/paderborn/processed/resampled_12k/"
    "paderborn_resampled_manifest_corrected.csv"
)

OUTPUT_DIR = PROJECT / "data/combined/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 12000
WINDOW_SIZE = 2048
STEP_SIZE = 1024

# --------------------------------------------------
# Load recording manifests
# --------------------------------------------------

cwru = pd.read_csv(CWRU_MANIFEST)

paderborn = pd.read_csv(PADERBORN_MANIFEST)

# Keep only the recordings provisionally marked CANDIDATE.
paderborn = paderborn[
    paderborn["qc_decision"] == "CANDIDATE"
].copy()

# Add common labels and domain information.
cwru["label"] = cwru["condition"].apply(
    lambda x: 0 if x == "normal" else 1
)

cwru["domain"] = "cwru"

paderborn["label"] = paderborn["condition"].apply(
    lambda x: 0 if x == "K001" else 1
)

paderborn["domain"] = "paderborn"

# Standardize recording ID column.
paderborn["recording_id"] = paderborn["file"].apply(
    lambda x: Path(x).stem
)

# Combine manifests.
recordings = pd.concat(
    [cwru, paderborn],
    ignore_index=True,
    sort=False
)

print("COMBINED WINDOW GENERATION")
print("=" * 65)

print("CWRU recordings:", len(cwru))
print("Paderborn candidate recordings:", len(paderborn))
print("Total recordings:", len(recordings))

# --------------------------------------------------
# Generate windows
# --------------------------------------------------

windows = []
fft_features = []
metadata = []

errors = []

for _, row in recordings.iterrows():

    try:
        signal_path = PROJECT / row["output_file"]

        signal = np.load(signal_path).astype(np.float64)

        if len(signal) < WINDOW_SIZE:
            raise ValueError("Signal shorter than one window")

        if not np.all(np.isfinite(signal)):
            raise ValueError("NaN or infinite values detected")

        window_number = 0

        for start in range(
            0,
            len(signal) - WINDOW_SIZE + 1,
            STEP_SIZE
        ):

            end = start + WINDOW_SIZE

            segment = signal[start:end].copy()

            # Per-window normalization.
            mean = np.mean(segment)
            std = np.std(segment)

            if std < 1e-10:
                continue

            normalized = (segment - mean) / std

            # 2048-point real FFT: 1025 bins.
            spectrum = np.abs(
                np.fft.rfft(normalized, n=WINDOW_SIZE)
            )

            windows.append(normalized.astype(np.float32))

            fft_features.append(
                spectrum.astype(np.float32)
            )

            metadata.append({
                "window_id": (
                    f"{row['domain']}_"
                    f"{row['recording_id']}_"
                    f"{window_number}"
                ),
                "recording_id": row["recording_id"],
                "domain": row["domain"],
                "condition": row["condition"],
                "label": int(row["label"]),
                "start_sample": start,
                "end_sample": end,
                "start_time_s": start / FS,
                "end_time_s": end / FS,
            })

            window_number += 1

    except Exception as error:

        errors.append({
            "recording_id": row.get("recording_id", "unknown"),
            "domain": row.get("domain", "unknown"),
            "error": str(error),
        })

    if len(metadata) > 0 and len(metadata) % 1000 < 20:
        print("Windows generated:", len(metadata))

# --------------------------------------------------
# Convert to arrays and save
# --------------------------------------------------

X_signal = np.asarray(windows, dtype=np.float32)

X_fft = np.asarray(fft_features, dtype=np.float32)

metadata_df = pd.DataFrame(metadata)

np.savez_compressed(
    OUTPUT_DIR / "combined_windows.npz",
    X_signal=X_signal,
    X_fft=X_fft,
    y=metadata_df["label"].to_numpy(dtype=np.int64),
)

metadata_df.to_csv(
    OUTPUT_DIR / "combined_metadata.csv",
    index=False
)

pd.DataFrame(errors).to_csv(
    OUTPUT_DIR / "window_generation_errors.csv",
    index=False
)

# --------------------------------------------------
# Report
# --------------------------------------------------

print("\nWINDOW GENERATION SUMMARY")
print("=" * 65)

print("Signal windows:", X_signal.shape)
print("FFT features:", X_fft.shape)
print("Metadata rows:", len(metadata_df))
print("Errors:", len(errors))

if not metadata_df.empty:

    print("\nDOMAIN DISTRIBUTION")
    print(metadata_df["domain"].value_counts())

    print("\nCONDITION DISTRIBUTION")
    print(metadata_df["condition"].value_counts())

    print("\nBINARY LABEL DISTRIBUTION")
    print(metadata_df["label"].value_counts().sort_index())

    print("\nRECORDINGS PER DOMAIN")
    print(
        metadata_df.groupby("domain")["recording_id"].nunique()
    )

print("\nSaved dataset:", OUTPUT_DIR / "combined_windows.npz")
print("Saved metadata:", OUTPUT_DIR / "combined_metadata.csv")
print("Saved errors:", OUTPUT_DIR / "window_generation_errors.csv")

print("\nCOMBINED DATASET GENERATION COMPLETED")
