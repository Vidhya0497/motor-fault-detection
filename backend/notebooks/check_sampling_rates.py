
import scipy.io as sio
import numpy as np
import os

files = [
    "data/paderborn/raw/K001/K001/N09_M07_F10_K001_1.mat",
    "data/paderborn/raw/KA01/KA01/N09_M07_F10_KA01_1.mat",
    "data/paderborn/raw/KI01/KI01/N09_M07_F10_KI01_1.mat"
]

print("PADERBORN TIME AXIS INSPECTION")
print("=" * 60)

for file_path in files:

    data = sio.loadmat(file_path, simplify_cells=True)

    main_key = next(
        key for key in data
        if not key.startswith("__")
    )

    main = data[main_key]

    print("\nFILE:", os.path.basename(file_path))

    # Inspect all available X time axes
    for index, axis in enumerate(main["X"], start=1):

        values = np.asarray(axis["Data"]).flatten()

        print("\nX axis index:", index)
        print("Raster:", axis.get("Raster"))
        print("Number of time values:", len(values))

        if len(values) > 1:
            differences = np.diff(values)
            mean_interval = np.mean(differences)

            print("First time:", values[0])
            print("Last time:", values[-1])
            print("Mean time interval:", mean_interval)
            print("Estimated sampling rate:", 1 / mean_interval, "Hz")

    # Inspect vibration channel
    for channel in main["Y"]:

        if isinstance(channel, dict) and channel.get("Name") == "vibration_1":

            signal = np.asarray(channel["Data"]).flatten()

            print("\nVIBRATION CHANNEL")
            print("XIndex:", channel["XIndex"])
            print("Raster:", channel["Raster"])
            print("Vibration samples:", len(signal))

print("\n" + "=" * 60)
print("TIME AXIS INSPECTION COMPLETED")
