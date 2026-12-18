
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA_FILE = (
    ROOT
    / "data"
    / "paderborn"
    / "processed"
    / "unseen_bearing_evaluation"
    / "unseen_bearing_metadata.csv"
)

OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "n09_self_adapted_splits.csv"
)

CONDITION = "N09_M07_F10"

RANDOM_SEED = 42


# ============================================================
# 2. LOAD METADATA
# ============================================================

print("Loading Paderborn metadata...")

metadata = pd.read_csv(METADATA_FILE)

required_columns = {
    "recording_id",
    "condition",
    "label"
}

missing = required_columns - set(metadata.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

n09 = metadata[
    metadata["recording_id"].str.startswith(CONDITION)
].copy()

if n09.empty:
    raise ValueError("No N09 recordings found.")


# ============================================================
# 3. BUILD RECORDING-LEVEL TABLE
# ============================================================

recordings = (
    n09.groupby(
        ["recording_id", "condition", "label"],
        as_index=False
    )
    .size()
)

if recordings["recording_id"].duplicated().any():
    raise ValueError("Duplicate recording IDs found.")

print("\nAvailable recordings:")
print(
    recordings.groupby(
        ["condition", "label"]
    )["recording_id"]
    .nunique()
    .to_string()
)


# ============================================================
# 4. ASSIGN RECORDING ROLES
# ============================================================

assignments = []

for bearing_group in ["K002", "K003", "KA03", "KI03"]:

    group = recordings[
        recordings["condition"] == bearing_group
    ].copy()

    group = group.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    if bearing_group == "K002":

        if len(group) != 19:
            raise ValueError(
                f"Expected 19 K002 recordings, got {len(group)}"
            )

        group["role"] = "healthy_final_test"

        group.loc[:9, "role"] = (
            "healthy_reference_fit"
        )

    elif bearing_group == "K003":

        if len(group) != 19:
            raise ValueError(
                f"Expected 19 K003 recordings, got {len(group)}"
            )

        group["role"] = "healthy_final_test"

        group.loc[:4, "role"] = (
            "healthy_threshold_calibration"
        )

    elif bearing_group == "KA03":

        group["role"] = "fault_final_test"

    elif bearing_group == "KI03":

        group["role"] = "fault_final_test"

    assignments.append(
        group[
            [
                "recording_id",
                "condition",
                "label",
                "role"
            ]
        ]
    )


# ============================================================
# 5. COMBINE AND VALIDATE ASSIGNMENTS
# ============================================================

split = pd.concat(
    assignments,
    ignore_index=True
)

if split["recording_id"].duplicated().any():
    raise ValueError(
        "A recording has been assigned more than once."
    )

expected_roles = {
    "healthy_reference_fit",
    "healthy_threshold_calibration",
    "healthy_final_test",
    "fault_final_test"
}

if set(split["role"].unique()) != expected_roles:
    raise ValueError("Unexpected role assignments.")

# Check that only healthy recordings are used for
# reference fitting and threshold calibration.

healthy_roles = split[
    split["role"].isin([
        "healthy_reference_fit",
        "healthy_threshold_calibration"
    ])
]

if (healthy_roles["label"] != 0).any():
    raise ValueError(
        "Faulty recordings found in healthy adaptation data."
    )

# Verify the expected counts.

expected_counts = {
    ("K002", "healthy_reference_fit"): 10,
    ("K002", "healthy_final_test"): 9,
    ("K003", "healthy_threshold_calibration"): 5,
    ("K003", "healthy_final_test"): 14,
    ("KA03", "fault_final_test"): 20,
    ("KI03", "fault_final_test"): 19,
}

actual_counts = (
    split.groupby(
        ["condition", "role"]
    )["recording_id"]
    .nunique()
    .to_dict()
)

for key, expected in expected_counts.items():

    actual = actual_counts.get(key, 0)

    if actual != expected:
        raise ValueError(
            f"Count mismatch for {key}: "
            f"expected {expected}, got {actual}"
        )


# ============================================================
# 6. SAVE SPLIT
# ============================================================

split.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nN09 SELF-ADAPTED SPLIT")
print("=" * 65)

print(
    split.groupby(
        ["condition", "role"]
    )["recording_id"]
    .nunique()
    .to_string()
)

print("\nTotal recordings:", len(split))

print("\nSaved:")
print(OUTPUT_FILE)

print("\nSplit created and validated successfully.")
