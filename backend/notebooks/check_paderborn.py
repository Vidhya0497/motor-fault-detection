
import glob
import os
import scipy.io as sio
import numpy as np

# Three Paderborn bearing groups
folders = {
    "K001": "Healthy",
    "KA01": "Outer Race Fault",
    "KI01": "Inner Race Fault"
}

print("PADERBORN DATASET VERIFICATION")
print("=" * 50)

for folder, condition in folders.items():

    files = glob.glob(
        f"data/paderborn/raw/{folder}/**/*.mat",
        recursive=True
    )

    print("\n" + "=" * 50)
    print("BEARING:", folder)
    print("CONDITION:", condition)
    print("MAT files found:", len(files))

    if not files:
        print("ERROR: No MAT files found!")
        continue

    # Inspect first MAT file
    file_path = files[0]

    try:
        data = sio.loadmat(
            file_path,
            simplify_cells=True
        )

        main_key = next(
            key for key in data
            if not key.startswith("__")
        )

        main = data[main_key]

        # Find vibration_1 channel
        vibration_channel = None

        for channel in main["Y"]:
            if (
                isinstance(channel, dict)
                and channel.get("Name") == "vibration_1"
            ):
                vibration_channel = channel
                break

        if vibration_channel is None:
            print("ERROR: vibration_1 channel not found!")
            continue

        signal = np.asarray(
            vibration_channel["Data"],
            dtype=np.float64
        ).flatten()

        if signal.size == 0:
            print("ERROR: Vibration signal is empty!")
            continue

        print("Example file:", os.path.basename(file_path))
        print("Full path:", file_path)
        print("Signal name:", vibration_channel["Name"])
        print("Number of samples:", len(signal))
        print("Minimum amplitude:", round(float(np.min(signal)), 4))
        print("Maximum amplitude:", round(float(np.max(signal)), 4))
        print("Mean amplitude:", round(float(np.mean(signal)), 4))
        print("Standard deviation:", round(float(np.std(signal)), 4))
        print("Sampling rate: approximately 64,000 Hz")

        print("STATUS: SUCCESS")

    except Exception as error:
        print("ERROR:", error)

print("\n" + "=" * 50)
print("PADERBORN CHECK COMPLETED")
