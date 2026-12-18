
from pathlib import Path
import re

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

METADATA_FILE = (
    ROOT / "data" / "paderborn" / "processed"
    / "unseen_bearing_evaluation"
    / "unseen_bearing_metadata.csv"
)

OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "operating_condition_splits.csv"
SUMMARY_FILE = OUTPUT_DIR / "operating_condition_split_summary.csv"

CALIBRATION_PER_GROUP = 5
RANDOM_SEED = 2026

OPERATING_CONDITIONS = [
    "N09_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
    "N15_M07_F10",
]


# --------------------------------------------------
# LOAD AND VALIDATE METADATA
# --------------------------------------------------

print("Loading metadata...")

metadata = pd.read_csv(METADATA_FILE)

required = [
    "recording_id",
    "condition",
    "label",
    "split",
]

if not set(required).issubset(metadata.columns):
    raise ValueError("Required metadata columns are missing.")

print("Metadata windows:", len(metadata))
print("Unique recording IDs:", metadata["recording_id"].nunique())

# Check each recording has only one bearing group and label.
consistency = metadata.groupby("recording_id").agg(
    bearing_groups=("condition", "nunique"),
    labels=("label", "nunique"),
)

if (consistency["bearing_groups"] != 1).any():
    raise ValueError("A recording has multiple bearing groups.")

if (consistency["labels"] != 1).any():
    raise ValueError("A recording has multiple labels.")

# Build exactly one row per recording.
recordings = (
    metadata[["recording_id", "condition", "label"]]
    .drop_duplicates(subset=["recording_id"])
    .reset_index(drop=True)
)

# Count windows belonging to each recording.
window_counts = metadata.groupby("recording_id").size()

recordings["window_count"] = (
    recordings["recording_id"].map(window_counts)
)


# --------------------------------------------------
# PARSE OPERATING CONDITIONS FROM FILE NAMES
# --------------------------------------------------

pattern = (
    r"^(N\d+)_M(\d+)_F(\d+)_"
    r"(K\d{3}|KA\d{2}|KI\d{2})_(\d+)$"
)

operating_conditions = []
bearing_ids = []

for recording_id in recordings["recording_id"]:

    match = re.match(pattern, recording_id)

    if match is None:
        raise ValueError(
            f"Could not parse recording ID: {recording_id}"
        )

    speed, torque, force, bearing, number = match.groups()

    operating_conditions.append(
        f"{speed}_M{torque}_F{force}"
    )

    bearing_ids.append(bearing)

recordings["operating_condition"] = operating_conditions
recordings["bearing"] = bearing_ids

# Verify parsed bearing agrees with metadata.
if not (recordings["condition"] == recordings["bearing"]).all():
    raise ValueError(
        "Parsed bearing IDs do not match metadata conditions."
    )

if recordings["recording_id"].nunique() != len(recordings):
    raise ValueError("Duplicate recording IDs remain.")

print("\nRECORDINGS PER BEARING AND OPERATING CONDITION")

print(
    recordings.groupby(
        ["bearing", "operating_condition"]
    ).size().to_string()
)


# --------------------------------------------------
# CREATE FOUR HELD-OUT CONDITION EVALUATIONS
# --------------------------------------------------

all_assignments = []
summary_rows = []

for index, heldout in enumerate(OPERATING_CONDITIONS):

    print("\n" + "=" * 65)
    print("HELD-OUT CONDITION:", heldout)
    print("=" * 65)

    rng = np.random.default_rng(RANDOM_SEED + index)

    current = recordings.copy()

    current["evaluation_id"] = f"holdout_{heldout}"
    current["heldout_condition"] = heldout
    current["role"] = "not_used"

    heldout_mask = (
        current["operating_condition"] == heldout
    )

    # ----------------------------------------------
    # 1. HEALTHY REFERENCE FITTING
    # K002 recordings from the other three conditions.
    # ----------------------------------------------

    fit_mask = (
        (current["bearing"] == "K002")
        & (~heldout_mask)
    )

    current.loc[
        fit_mask, "role"
    ] = "healthy_reference_fit"

    # ----------------------------------------------
    # 2. HEALTHY K002 CALIBRATION AND TEST
    # ----------------------------------------------

    k002_ids = current.loc[
        (current["bearing"] == "K002") & heldout_mask,
        "recording_id",
    ].to_numpy()

    if len(k002_ids) <= CALIBRATION_PER_GROUP:
        raise ValueError(
            f"Insufficient K002 recordings for {heldout}"
        )

    shuffled = rng.permutation(k002_ids)

    k002_cal_ids = set(
        shuffled[:CALIBRATION_PER_GROUP]
    )

    k002_test_ids = set(
        shuffled[CALIBRATION_PER_GROUP:]
    )

    current.loc[
        current["recording_id"].isin(k002_cal_ids),
        "role",
    ] = "healthy_threshold_calibration"

    current.loc[
        current["recording_id"].isin(k002_test_ids),
        "role",
    ] = "healthy_final_test"

    # ----------------------------------------------
    # 3. HEALTHY K003 CALIBRATION AND TEST
    # ----------------------------------------------

    k003_ids = current.loc[
        (current["bearing"] == "K003") & heldout_mask,
        "recording_id",
    ].to_numpy()

    if len(k003_ids) <= CALIBRATION_PER_GROUP:
        raise ValueError(
            f"Insufficient K003 recordings for {heldout}"
        )

    shuffled = rng.permutation(k003_ids)

    k003_cal_ids = set(
        shuffled[:CALIBRATION_PER_GROUP]
    )

    k003_test_ids = set(
        shuffled[CALIBRATION_PER_GROUP:]
    )

    current.loc[
        current["recording_id"].isin(k003_cal_ids),
        "role",
    ] = "healthy_threshold_calibration"

    current.loc[
        current["recording_id"].isin(k003_test_ids),
        "role",
    ] = "healthy_final_test"

    # ----------------------------------------------
    # 4. FAULTY FINAL TEST
    # KA03 = outer race
    # KI03 = inner race
    # ----------------------------------------------

    fault_mask = (
        current["bearing"].isin(["KA03", "KI03"])
        & heldout_mask
    )

    current.loc[
        fault_mask, "role"
    ] = "fault_final_test"

    # ----------------------------------------------
    # VALIDATE NO RECORDING OVERLAP
    # ----------------------------------------------

    fit_ids = set(
        current.loc[
            current["role"] == "healthy_reference_fit",
            "recording_id",
        ]
    )

    calibration_ids = set(
        current.loc[
            current["role"] == "healthy_threshold_calibration",
            "recording_id",
        ]
    )

    test_ids = set(
        current.loc[
            current["role"].isin([
                "healthy_final_test",
                "fault_final_test",
            ]),
            "recording_id",
        ]
    )

    assert len(fit_ids) == 57, (
        f"Expected 57 fit recordings, got {len(fit_ids)}"
    )

    assert len(calibration_ids) == 10, (
        f"Expected 10 calibration recordings, "
        f"got {len(calibration_ids)}"
    )

    assert not (fit_ids & calibration_ids)
    assert not (fit_ids & test_ids)
    assert not (calibration_ids & test_ids)

    assert len(k002_cal_ids) == 5
    assert len(k003_cal_ids) == 5

    # ----------------------------------------------
    # PRINT COUNTS
    # ----------------------------------------------

    print("\nASSIGNMENT SUMMARY")

    for role in [
        "healthy_reference_fit",
        "healthy_threshold_calibration",
        "healthy_final_test",
        "fault_final_test",
        "not_used",
    ]:

        group = current[current["role"] == role]

        print(
            f"{role:35s}"
            f" {len(group):3d} recordings"
            f" {group['window_count'].sum():5d} windows"
        )

        summary_rows.append({
            "evaluation_id": f"holdout_{heldout}",
            "heldout_condition": heldout,
            "role": role,
            "recordings": len(group),
            "windows": int(group["window_count"].sum()),
        })

    print("\nPASS: fitting, calibration and test recordings are separate.")

    all_assignments.append(current)


# --------------------------------------------------
# SAVE FILES
# --------------------------------------------------

assignments = pd.concat(
    all_assignments,
    ignore_index=True,
)

summary = pd.DataFrame(summary_rows)

assignments.to_csv(OUTPUT_FILE, index=False)
summary.to_csv(SUMMARY_FILE, index=False)

print("\n" + "=" * 65)
print("ALL FOUR SPLITS CREATED SUCCESSFULLY")
print("=" * 65)

print("Assignment file:", OUTPUT_FILE)
print("Summary file:", SUMMARY_FILE)

print("\nFINAL SUMMARY:")
print(summary.to_string(index=False))
