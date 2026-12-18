
import glob
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

files = glob.glob(
    "data/paderborn/raw/K001/**/*.mat",
    recursive=True
)

file_path = files[0]
data = sio.loadmat(file_path, simplify_cells=True)

main_key = next(k for k in data if not k.startswith("__"))
main = data[main_key]

# Get actual vibration signal
vibration = np.asarray(
    main["Y"][6]["Data"],
    dtype=np.float64
).flatten()

print("Signal:", main["Y"][6]["Name"])
print("Samples:", len(vibration))
print("Minimum:", np.min(vibration))
print("Maximum:", np.max(vibration))
print("Standard deviation:", np.std(vibration))

plt.figure(figsize=(12, 5))
plt.plot(vibration[:3000])
plt.title("Paderborn K001 - Vibration Signal")
plt.xlabel("Sample Number")
plt.ylabel("Vibration Amplitude")
plt.grid(True)
plt.tight_layout()
plt.show()
