
import scipy.io as sio
import numpy as np
import os

files = [
    "data/paderborn/raw/K001/K001/N09_M07_F10_K001_1.mat",
    "data/paderborn/raw/KA01/KA01/N09_M07_F10_KA01_1.mat",
    "data/paderborn/raw/KI01/KI01/N09_M07_F10_KI01_1.mat"
]

print("PADERBORN TIME INTERVAL VERIFICATION")
print("=" * 55)

for file_path in files:

    data = sio.loadmat(file_path, simplify_cells=True)

    main_key = next(
        key for key in data
        if not key.startswith("__")
    )

    main = data[main_key]

    # XIndex 2 corresponds to the second time axis
    time_axis = np.asarray(
        main["X"][1]["Data"],
        dtype=np.float64
    ).flatten()

    intervals = np.diff(time_axis)

    print("\nFile:", os.path.basename(file_path))
    print("Number of intervals:", len(intervals))
    print("Mean interval:", np.mean(intervals))
    print("Median interval:", np.median(intervals))
    print("Minimum interval:", np.min(intervals))
    print("Maximum interval:", np.max(intervals))
    print("Interval standard deviation:", np.std(intervals))
    print("Estimated rate from median:", 1 / np.median(intervals), "Hz")

print("\nTIME INTERVAL CHECK COMPLETED")
