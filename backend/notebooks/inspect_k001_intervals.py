
import scipy.io as sio
import numpy as np

file_path = (
    "data/paderborn/raw/K001/K001/"
    "N09_M07_F10_K001_1.mat"
)

data = sio.loadmat(file_path, simplify_cells=True)
main_key = next(k for k in data if not k.startswith("__"))
main = data[main_key]

time_axis = np.asarray(
    main["X"][1]["Data"], dtype=np.float64
).flatten()

intervals = np.diff(time_axis)
typical = np.median(intervals)

# Find intervals that are unusually short
bad_indices = np.where(intervals < typical * 0.95)[0]

print("K001 UNUSUAL INTERVAL INSPECTION")
print("=" * 55)

print("Typical interval:", typical)
print("Unusual intervals:", len(bad_indices))

print("\nFirst 20 unusual intervals:")
for index in bad_indices[:20]:
    print(
        "Index:", index,
        "| Previous time:", time_axis[index],
        "| Next time:", time_axis[index + 1],
        "| Interval:", intervals[index]
    )

print("\nINTERVAL PERCENTILES")
for percentile in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
    print(
        f"{percentile}%:",
        np.percentile(intervals, percentile)
    )

print("\nUNUSUAL INTERVAL POSITION")
if len(bad_indices) > 0:
    print("First index:", bad_indices[0])
    print("Last index:", bad_indices[-1])
    print(
        "Percentage of recording:",
        bad_indices[-1] / len(intervals) * 100
    )

print("\nINSPECTION COMPLETED")
