
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

file_path = (
    "data/paderborn/raw/K001/K001/"
    "N09_M07_F10_K001_1.mat"
)

data = sio.loadmat(file_path, simplify_cells=True)
main_key = next(k for k in data if not k.startswith("__"))
main = data[main_key]

# Extract vibration channel
y_channels = main["Y"]

vibration = None

for channel in y_channels:
    if channel["Name"] == "vibration_1":
        vibration = np.asarray(
            channel["Data"], dtype=np.float64
        ).flatten()
        break

if vibration is None:
    raise ValueError("vibration_1 channel not found")

# Time axis
time_axis = np.asarray(
    main["X"][1]["Data"], dtype=np.float64
).flatten()

# Unusual interval region
start = 212400
end = 213160

print("VIBRATION REGION CHECK")
print("=" * 55)

print("Vibration samples:", len(vibration))
print("Time-axis samples:", len(time_axis))
print("Selected region:", start, "to", end)

region = vibration[start:end]

print("Region minimum:", np.min(region))
print("Region maximum:", np.max(region))
print("Region mean:", np.mean(region))
print("Region standard deviation:", np.std(region))

# Plot vibration against sample index
plt.figure(figsize=(12, 4))
plt.plot(np.arange(start, end), region)
plt.axvline(212442, linestyle="--", label="Unusual section start")
plt.axvline(213119, linestyle="--", label="Unusual section end")
plt.title("K001 Vibration Around Time-Axis Irregularity")
plt.xlabel("Sample index")
plt.ylabel("Vibration amplitude")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nVIBRATION REGION CHECK COMPLETED")
