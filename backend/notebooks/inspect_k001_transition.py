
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
bad_indices = np.where(intervals < typical * 0.95)[0]

first = bad_indices[0]
last = bad_indices[-1]

print("K001 TRANSITION INSPECTION")
print("=" * 60)

print("First unusual interval:", first)
print("Last unusual interval:", last)

print("\nIntervals BEFORE unusual section:")
for i in range(first - 5, first + 3):
    print(i, intervals[i])

print("\nIntervals AFTER unusual section:")
for i in range(last - 2, last + 6):
    print(i, intervals[i])

print("\nTIME AXIS AROUND FIRST TRANSITION:")
for i in range(first - 3, first + 5):
    print(i, time_axis[i])

print("\nTIME AXIS AROUND LAST TRANSITION:")
for i in range(last - 2, last + 6):
    print(i, time_axis[i])

print("\nTIME AXIS SUMMARY")
print("First timestamp:", time_axis[0])
print("Last timestamp:", time_axis[-1])
print("Total timestamps:", len(time_axis))

print("\nTRANSITION INSPECTION COMPLETED")
