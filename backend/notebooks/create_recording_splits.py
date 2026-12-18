
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT / "data/combined/processed/combined_metadata.csv"
)

OUTPUT_DIR = PROJECT / "data/combined/processed"
metadata = pd.read_csv(METADATA_PATH)

# One row per original recording.
recordings = metadata[
    ["recording_id", "domain", "condition", "label"]
].drop_duplicates()

assert not recordings["recording_id"].duplicated().any()

# --------------------------------------------------
# 1. CWRU source split
# --------------------------------------------------

cwru = recordings[recordings["domain"] == "cwru"].copy()

source_train, source_test = train_test_split(
    cwru,
    test_size=0.30,
    random_state=42,
    stratify=cwru["label"]
)

# --------------------------------------------------
# 2. Paderborn target split
# --------------------------------------------------

paderborn = recordings[
    recordings["domain"] == "paderborn"
].copy()

# Split healthy recordings separately:
# 30% for adaptation, 70% for final testing.
healthy = paderborn[paderborn["label"] == 0].copy()

adaptation, healthy_test = train_test_split(
    healthy,
    test_size=0.70,
    random_state=42
)

# All faulty recordings are reserved for final testing.
faulty_test = paderborn[paderborn["label"] == 1].copy()

target_test = pd.concat(
    [healthy_test, faulty_test],
    ignore_index=True
)

# --------------------------------------------------
# 3. Assign split names
# --------------------------------------------------

source_train = source_train.copy()
source_train["split"] = "source_train"

source_test = source_test.copy()
source_test["split"] = "source_test"

adaptation = adaptation.copy()
adaptation["split"] = "target_adaptation"

target_test = target_test.copy()
target_test["split"] = "target_test"

split_recordings = pd.concat(
    [source_train, source_test, adaptation, target_test],
    ignore_index=True
)

# --------------------------------------------------
# 4. Verify no recording leakage
# --------------------------------------------------

split_sets = {
    name: set(group["recording_id"])
    for name, group in split_recordings.groupby("split")
}

names = list(split_sets)

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        overlap = split_sets[names[i]] & split_sets[names[j]]

        assert len(overlap) == 0, (
            f"Recording leakage between {names[i]} and {names[j]}"
        )

# --------------------------------------------------
# 5. Save recording and window-level split files
# --------------------------------------------------

split_recordings.to_csv(
    OUTPUT_DIR / "recording_splits.csv",
    index=False
)

window_metadata = metadata.merge(
    split_recordings[["recording_id", "split"]],
    on="recording_id",
    how="left",
    validate="many_to_one"
)

assert window_metadata["split"].notna().all()

window_metadata.to_csv(
    OUTPUT_DIR / "window_splits.csv",
    index=False
)

print("\nRECORDING-LEVEL SPLIT SUMMARY")
print("=" * 60)

print("\nRecording counts:")
print(split_recordings["split"].value_counts())

print("\nRecordings by split and condition:")
print(
    split_recordings.groupby(
        ["split", "condition"]
    ).size()
)

print("\nWindow counts:")
print(window_metadata["split"].value_counts())

print("\nDomain and split:")
print(
    split_recordings.groupby(
        ["domain", "split"]
    ).size()
)

print("\nRecording leakage check: PASSED")
print("Window metadata rows:", len(window_metadata))
print("Saved recording_splits.csv")
print("Saved window_splits.csv")
