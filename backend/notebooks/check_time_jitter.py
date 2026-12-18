
import scipy.io as sio
import numpy as np
import os

files = [
    "data/paderborn/raw/K001/K001/N09_M07_F10_K001_1.mat",
    "data/paderborn/raw/KA01/KA01/N09_M07_F10_KA01_1.mat",
    "data/paderborn/raw/KI01/KI01/N09_M07_F10_KI01_1.mat"
]

print("PADERBORN TIME JITTER ANALYSIS")
print("=" * 60)

for file_path in files:
    data = sio.loadmat(file_path, simplify_cells=True)
    main_key = next(k for k in data if not k.startswith("__"))
    main = data[main_key]

    time_axis = np.asarray(
        main["X"][1]["Data"], dtype=np.float64
    ).flatten()

    intervals = np.diff(time_axis)
    typical = np.median(intervals)

    print("\nFile:", os.path.basename(file_path))
    print("Typical interval:", typical)
    print("Intervals below 95% of typical:",
          np.sum(intervals < typical * 0.95))
    print("Intervals below 90% of typical:",
          np.sum(intervals < typical * 0.90))
    print("Intervals above 105% of typical:",
          np.sum(intervals > typical * 1.05))
    print("Intervals above 110% of typical:",
          np.sum(intervals > typical * 1.10))
    print("Total intervals:", len(intervals))

print("\nJITTER ANALYSIS COMPLETED")
