
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/combined/processed/combined_windows.npz"
)

METADATA_PATH = (
    ROOT / "data/combined/processed/combined_metadata.csv"
)

SPLIT_PATH = (
    ROOT / "data/combined/processed/window_splits.csv"
)

OUTPUT_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nDOMAIN SIGNAL COMPARISON")
print("=" * 65)

data = np.load(DATA_PATH)

X = data["X_signal"].astype(np.float64)

metadata = pd.read_csv(METADATA_PATH)

split_metadata = pd.read_csv(SPLIT_PATH)

print("Total windows:", len(X))
print("Signal shape:", X.shape)

print("\nMetadata columns:")
print(metadata.columns.tolist())

print("\nSplit metadata columns:")
print(split_metadata.columns.tolist())


# ============================================================
# 3. VALIDATE AND MERGE METADATA
# ============================================================

if len(X) != len(metadata):

    raise ValueError(
        "Signal and metadata row counts do not match."
    )

if "window_id" not in metadata.columns:

    raise ValueError(
        "window_id missing from combined_metadata.csv"
    )

if "window_id" not in split_metadata.columns:

    raise ValueError(
        "window_id missing from window_splits.csv"
    )

if split_metadata["window_id"].duplicated().any():

    raise ValueError(
        "Duplicate window_id found in window_splits.csv"
    )

metadata = metadata.merge(
    split_metadata[["window_id", "split"]],
    on="window_id",
    how="left",
    validate="one_to_one"
)

if metadata["split"].isna().any():

    raise ValueError(
        "Some windows do not have split assignments."
    )

required_columns = [
    "domain",
    "condition",
    "label",
    "split",
    "recording_id"
]

for column in required_columns:

    if column not in metadata.columns:

        raise ValueError(
            f"Missing metadata column: {column}"
        )

print("\nMetadata merged successfully.")

print("\nSplit distribution:")
print(metadata["split"].value_counts())


# ============================================================
# 4. CALCULATE SIGNAL FEATURES
# ============================================================

def calculate_features(signal):

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    mean_value = np.mean(signal)

    std_value = np.std(signal)

    rms = np.sqrt(
        np.mean(signal ** 2)
    )

    peak = np.max(
        np.abs(signal)
    )

    peak_to_peak = (
        np.max(signal) - np.min(signal)
    )

    crest_factor = (
        peak / rms if rms > 1e-12 else 0.0
    )

    # Frequency-domain analysis
    spectrum = np.abs(
        np.fft.rfft(signal)
    )

    power = spectrum ** 2

    frequencies = np.fft.rfftfreq(
        len(signal),
        d=1 / 12000
    )

    total_power = np.sum(power)

    if total_power > 0:

        spectral_centroid = (
            np.sum(frequencies * power)
            / total_power
        )

        dominant_frequency = frequencies[
            np.argmax(power)
        ]

        low_band = np.sum(
            power[
                (frequencies >= 0) &
                (frequencies < 1000)
            ]
        )

        mid_band = np.sum(
            power[
                (frequencies >= 1000) &
                (frequencies < 3000)
            ]
        )

        high_band = np.sum(
            power[
                (frequencies >= 3000) &
                (frequencies <= 6000)
            ]
        )

        low_ratio = low_band / total_power

        mid_ratio = mid_band / total_power

        high_ratio = high_band / total_power

    else:

        spectral_centroid = 0.0

        dominant_frequency = 0.0

        low_ratio = 0.0

        mid_ratio = 0.0

        high_ratio = 0.0

    return {

        "mean": mean_value,

        "std": std_value,

        "rms": rms,

        "peak": peak,

        "peak_to_peak": peak_to_peak,

        "crest_factor": crest_factor,

        "spectral_centroid": spectral_centroid,

        "dominant_frequency": dominant_frequency,

        "low_frequency_ratio": low_ratio,

        "mid_frequency_ratio": mid_ratio,

        "high_frequency_ratio": high_ratio
    }


# ============================================================
# 5. CALCULATE FEATURES FOR ALL WINDOWS
# ============================================================

print("\nCalculating signal features...")

feature_rows = []

for i in range(len(X)):

    features = calculate_features(X[i])

    features["domain"] = metadata.iloc[i]["domain"]

    features["condition"] = metadata.iloc[i]["condition"]

    features["label"] = metadata.iloc[i]["label"]

    features["split"] = metadata.iloc[i]["split"]

    features["recording_id"] = metadata.iloc[i]["recording_id"]

    feature_rows.append(features)

    if (i + 1) % 2000 == 0:

        print(
            f"Processed {i + 1}/{len(X)} windows"
        )


features_df = pd.DataFrame(feature_rows)

print("\nFeature calculation completed.")

print("Feature table shape:", features_df.shape)


# ============================================================
# 6. SAVE FEATURE TABLE
# ============================================================

feature_path = (
    OUTPUT_DIR / "domain_signal_features.csv"
)

features_df.to_csv(
    feature_path,
    index=False
)

print("\nFeature table saved:")
print(feature_path)


# ============================================================
# 7. DEFINE NUMERIC FEATURES
# ============================================================

numeric_features = [

    "mean",

    "std",

    "rms",

    "peak",

    "peak_to_peak",

    "crest_factor",

    "spectral_centroid",

    "dominant_frequency",

    "low_frequency_ratio",

    "mid_frequency_ratio",

    "high_frequency_ratio"
]


# ============================================================
# 8. DOMAIN-LEVEL COMPARISON
# ============================================================

print("\nDOMAIN-LEVEL FEATURE SUMMARY")

print("=" * 65)

domain_summary = features_df.groupby(
    "domain"
)[numeric_features].agg(
    ["mean", "std"]
)

print(
    domain_summary.round(5).to_string()
)

domain_summary.to_csv(
    OUTPUT_DIR / "domain_feature_summary.csv"
)


# ============================================================
# 9. CONDITION-LEVEL COMPARISON
# ============================================================

print("\nCONDITION-LEVEL FEATURE SUMMARY")

print("=" * 65)

condition_summary = features_df.groupby(
    ["domain", "condition"]
)[numeric_features].mean()

print(
    condition_summary.round(5).to_string()
)

condition_summary.to_csv(
    OUTPUT_DIR / "condition_feature_summary.csv"
)


# ============================================================
# 10. HEALTHY VS FAULTY COMPARISON
# ============================================================

print("\nHEALTHY VS FAULTY FEATURE COMPARISON")

print("=" * 65)

class_summary = features_df.groupby(
    ["domain", "label"]
)[numeric_features].mean()

print(
    class_summary.round(5).to_string()
)

class_summary.to_csv(
    OUTPUT_DIR / "domain_class_feature_summary.csv"
)


# ============================================================
# 11. TARGET TEST FEATURE SUMMARY
# ============================================================

print("\nPADERBORN TARGET TEST SUMMARY")

print("=" * 65)

target_test = features_df[
    (features_df["domain"] == "paderborn") &
    (features_df["split"] == "target_test")
]

if len(target_test) > 0:

    target_summary = target_test.groupby(
        "label"
    )[numeric_features].mean()

    print(
        target_summary.round(5).to_string()
    )

    target_summary.to_csv(
        OUTPUT_DIR / "paderborn_target_test_features.csv"
    )

else:

    print("No Paderborn target test windows found.")


# ============================================================
# 12. PLOT DOMAIN FEATURE DISTRIBUTIONS
# ============================================================

print("\nGenerating comparison plots...")

plot_features = [

    "rms",

    "crest_factor",

    "spectral_centroid",

    "dominant_frequency",

    "low_frequency_ratio",

    "mid_frequency_ratio",

    "high_frequency_ratio"
]

for feature in plot_features:

    plt.figure(figsize=(9, 5))

    for domain in ["cwru", "paderborn"]:

        values = features_df.loc[
            features_df["domain"] == domain,
            feature
        ]

        plt.hist(
            values,
            bins=40,
            alpha=0.5,
            label=domain,
            density=True
        )

    plt.title(
        f"Domain Comparison: {feature}"
    )

    plt.xlabel(feature)

    plt.ylabel("Density")

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR / f"domain_{feature}.png"
    )

    plt.savefig(
        plot_path,
        dpi=150
    )

    plt.close()

    print("Saved:", plot_path.name)


# ============================================================
# 13. HEALTHY AND FAULTY DISTRIBUTION PLOTS
# ============================================================

for feature in [
    "rms",
    "crest_factor",
    "spectral_centroid"
]:

    plt.figure(figsize=(10, 5))

    for domain in ["cwru", "paderborn"]:

        for label, label_name in [
            (0, "Healthy"),
            (1, "Faulty")
        ]:

            subset = features_df[
                (features_df["domain"] == domain) &
                (features_df["label"] == label)
            ]

            plt.hist(
                subset[feature],
                bins=35,
                alpha=0.35,
                density=True,
                label=f"{domain} - {label_name}"
            )

    plt.title(
        f"Healthy/Faulty Feature Comparison: {feature}"
    )

    plt.xlabel(feature)

    plt.ylabel("Density")

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR /
        f"class_comparison_{feature}.png"
    )

    plt.savefig(
        plot_path,
        dpi=150
    )

    plt.close()

    print("Saved:", plot_path.name)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\nGENERATED OUTPUT FILES")

print("=" * 65)

output_files = [

    "domain_signal_features.csv",

    "domain_feature_summary.csv",

    "condition_feature_summary.csv",

    "domain_class_feature_summary.csv",

    "paderborn_target_test_features.csv",

    "domain_rms.png",

    "domain_crest_factor.png",

    "domain_spectral_centroid.png",

    "domain_dominant_frequency.png",

    "domain_low_frequency_ratio.png",

    "domain_mid_frequency_ratio.png",

    "domain_high_frequency_ratio.png"
]

for filename in output_files:

    print(filename)

print("\nDOMAIN SIGNAL COMPARISON COMPLETED.")
