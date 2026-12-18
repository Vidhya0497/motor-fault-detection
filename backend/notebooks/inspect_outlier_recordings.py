
import os
import numpy as np
import pandas as pd
import scipy.io as sio

files = [
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_17.mat",
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_2.mat",
    "data/paderborn/raw/KA01/KA01/N15_M07_F04_KA01_16.mat",
    "data/paderborn/raw/KA01/KA01/N15_M07_F10_KA01_15.mat"
]

print("OUTLIER RECORDING INVESTIGATION")
print("=" * 65)

for file_path in files:

    data = sio.loadmat(file_path, simplify_cells=True)
    main_key = next(k for k in data if not k.startswith("__"))
    main = data[main_key]

    vibration_channel = next(
        ch for ch in main["Y"]
        if ch["Name"] == "vibration_1"
    )

    vibration = np.asarray(
        vibration_channel["Data"], dtype=np.float64
    ).flatten()

    x_index = int(vibration_channel["XIndex"])

    time_axis = np.asarray(
        main["X"][x_index - 1]["Data"],
        dtype=np.float64
    ).flatten()

    dt = np.diff(time_axis)

    print("\nFILE:", os.path.basename(file_path))
    print("-" * 55)

    print("Vibration samples:", len(vibration))
    print("Time samples:", len(time_axis))
    print("Duration:", time_axis[-1] - time_axis[0])

    print("Sampling rate from duration:",
          (len(time_axis) - 1) /
          (time_axis[-1] - time_axis[0]))

    print("Mean interval:", np.mean(dt))
    print("Median interval:", np.median(dt))
    print("Minimum interval:", np.min(dt))
    print("Maximum interval:", np.max(dt))

    print("Unique intervals (rounded to 10 decimals):")
    values, counts = np.unique(
        np.round(dt, 10), return_counts=True
    )

    order = np.argsort(counts)[::-1]

    for idx in order[:10]:
        print(values[idx], ":", counts[idx])

    print("Non-positive intervals:", np.sum(dt <= 0))

print("\nINVESTIGATION COMPLETED")
