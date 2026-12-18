
import glob
import scipy.io as sio
import numpy as np

folders = {
    "K001": "Healthy",
    "KA01": "Outer Race Fault",
    "KI01": "Inner Race Fault"
}

for folder, condition in folders.items():

    files = glob.glob(
        f"data/paderborn/raw/{folder}/**/*.mat",
        recursive=True
    )

    if not files:
        print(f"\n{folder}: NO FILES FOUND")
        continue

    file_path = files[0]
    data = sio.loadmat(file_path, simplify_cells=True)

    main_key = next(
        k for k in data if not k.startswith("__")
    )
    main = data[main_key]

    channels = main["Y"]

    if isinstance(channels, dict):
        channels = [channels]

    vibration_channel = next(
        ch for ch in channels
        if ch.get("Name") == "vibration_1"
    )

    signal = np.asarray(
        vibration_channel["Data"],
        dtype=np.float64
    ).flatten()

    measurement = main["Description"]["Measurement"]

    print("\n------------------------------")
    print("Bearing:", folder)
    print("Expected condition:", condition)
    print("File:", file_path)
    print("Channel:", vibration_channel["Name"])
    print("Sampling rate: nominally 64000 Hz")
    print("Number of samples:", len(signal))
    print("Minimum:", round(np.min(signal), 4))
    print("Maximum:", round(np.max(signal), 4))
    print("Standard deviation:", round(np.std(signal), 4))
    print("Measurement length:", measurement["Length"])
    print("------------------------------")
