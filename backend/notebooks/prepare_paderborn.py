
import glob
import os
import csv
import numpy as np
import scipy.io as sio

# -----------------------------------------
# SETTINGS
# -----------------------------------------

FOLDERS = {
    "K001": ("healthy", 0),
    "KA01": ("outer_race", 2),
    "KI01": ("inner_race", 1)
}

WINDOW_SIZE = 4096
SAMPLE_RATE = 64000

OUTPUT_DIR = "data/paderborn/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

all_windows = []
all_labels = []
all_conditions = []
all_recording_ids = []

manifest = []
failed_files = []

# -----------------------------------------
# FUNCTION: EXTRACT VIBRATION SIGNAL
# -----------------------------------------

def extract_vibration(file_path):

    data = sio.loadmat(
        file_path,
        simplify_cells=True
    )

    main_key = next(
        key for key in data
        if not key.startswith("__")
    )

    main = data[main_key]

    channels = main["Y"]

    if isinstance(channels, dict):
        channels = [channels]

    vibration_channel = None

    for channel in channels:

        if (
            isinstance(channel, dict)
            and channel.get("Name") == "vibration_1"
        ):
            vibration_channel = channel
            break

    if vibration_channel is None:
        raise ValueError("vibration_1 channel not found")

    signal = np.asarray(
        vibration_channel["Data"],
        dtype=np.float32
    ).flatten()

    if len(signal) == 0:
        raise ValueError("Empty vibration signal")

    return signal


# -----------------------------------------
# PROCESS ALL RECORDINGS
# -----------------------------------------

print("=" * 55)
print("PADERBORN DATASET PREPARATION")
print("=" * 55)

for folder, (condition, label) in FOLDERS.items():

    files = sorted(glob.glob(
        f"data/paderborn/raw/{folder}/**/*.mat",
        recursive=True
    ))

    print(f"\nProcessing {folder}: {condition}")
    print("Files found:", len(files))

    for file_path in files:

        recording_id = os.path.splitext(
            os.path.basename(file_path)
        )[0]

        try:

            signal = extract_vibration(file_path)

            # Divide recording into non-overlapping windows
            number_of_windows = len(signal) // WINDOW_SIZE

            if number_of_windows == 0:
                raise ValueError("Signal too short")

            usable_length = number_of_windows * WINDOW_SIZE

            windows = signal[:usable_length].reshape(
                number_of_windows,
                WINDOW_SIZE
            )

            all_windows.append(windows)

            all_labels.extend(
                [label] * number_of_windows
            )

            all_conditions.extend(
                [condition] * number_of_windows
            )

            all_recording_ids.extend(
                [recording_id] * number_of_windows
            )

            manifest.append({
                "recording_id": recording_id,
                "folder": folder,
                "condition": condition,
                "label": label,
                "samples": len(signal),
                "windows": number_of_windows,
                "status": "SUCCESS"
            })

        except Exception as error:

            failed_files.append({
                "file": file_path,
                "error": str(error)
            })

            print("FAILED:", recording_id, error)


# -----------------------------------------
# COMBINE ALL WINDOWS
# -----------------------------------------

if not all_windows:
    raise RuntimeError("No valid vibration windows extracted")

X = np.concatenate(all_windows, axis=0)

y = np.asarray(all_labels, dtype=np.int64)

conditions = np.asarray(all_conditions)

recording_ids = np.asarray(all_recording_ids)

# -----------------------------------------
# SAVE PROCESSED DATASET
# -----------------------------------------

dataset_path = os.path.join(
    OUTPUT_DIR,
    "paderborn_windows.npz"
)

np.savez_compressed(
    dataset_path,
    X=X,
    y=y,
    conditions=conditions,
    recording_ids=recording_ids,
    label_names=np.array([
        "healthy",
        "inner_race",
        "outer_race"
    ])
)

# -----------------------------------------
# SAVE RECORDING MANIFEST
# -----------------------------------------

manifest_path = os.path.join(
    OUTPUT_DIR,
    "recording_manifest.csv"
)

with open(
    manifest_path,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    fields = [
        "recording_id",
        "folder",
        "condition",
        "label",
        "samples",
        "windows",
        "status"
    ]

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(manifest)


# -----------------------------------------
# FINAL REPORT
# -----------------------------------------

print("\n" + "=" * 55)
print("DATASET PREPARATION COMPLETED")
print("=" * 55)

print("Total recordings processed:", len(manifest))
print("Failed recordings:", len(failed_files))
print("Total vibration windows:", len(X))
print("Window size:", WINDOW_SIZE)
print("Approximate sampling rate:", SAMPLE_RATE, "Hz")
print("Dataset shape:", X.shape)

print("\nCLASS DISTRIBUTION:")

for label, name in enumerate([
    "Healthy",
    "Inner Race",
    "Outer Race"
]):

    count = np.sum(y == label)

    print(name, ":", count, "windows")

print("\nSaved dataset:", dataset_path)
print("Saved manifest:", manifest_path)

if failed_files:
    print("\nWARNING: Some recordings failed.")
    for item in failed_files:
        print(item["file"], ":", item["error"])
else:
    print("\nAll recordings processed successfully!")
