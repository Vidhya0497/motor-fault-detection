
import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

files = [
    "data/paderborn/raw/K001/K001/N09_M07_F10_K001_1.mat",
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_1.mat",
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_17.mat",
    "data/paderborn/raw/KA01/KA01/N15_M07_F04_KA01_16.mat"
]

FS = 64000

fig, axes = plt.subplots(4, 1, figsize=(14, 12))

print("FIXED 64 kHz TIME GRID COMPARISON")
print("=" * 65)

for i, file_path in enumerate(files):

    data = sio.loadmat(file_path, simplify_cells=True)
    main_key = next(k for k in data if not k.startswith("__"))
    main = data[main_key]

    channel = next(
        ch for ch in main["Y"]
        if ch["Name"] == "vibration_1"
    )

    x_index = int(channel["XIndex"])

    t = np.asarray(
        main["X"][x_index - 1]["Data"],
        dtype=np.float64
    ).flatten()

    indices = np.arange(len(t))

    ideal_time = t[0] + indices / FS

    residual_us = (t - ideal_time) * 1e6

    axes[i].plot(t, residual_us, linewidth=0.5)
    axes[i].axhline(0, linestyle="--")
    axes[i].set_title(os.path.basename(file_path))
    axes[i].set_ylabel("Deviation (µs)")
    axes[i].set_xlabel("Time (seconds)")
    axes[i].grid(True, alpha=0.3)

    print("\nFILE:", os.path.basename(file_path))
    print("Samples:", len(t))
    print("Duration:", t[-1] - t[0])
    print("Deviation RMS (µs):",
          np.sqrt(np.mean(residual_us ** 2)))
    print("Deviation minimum (µs):",
          np.min(residual_us))
    print("Deviation maximum (µs):",
          np.max(residual_us))
    print("Deviation at 25%, 50%, 75% (µs):",
          np.percentile(residual_us, [25, 50, 75]))

plt.tight_layout()

output = (
    "data/paderborn/processed/"
    "nominal_64khz_comparison.png"
)

plt.savefig(output, dpi=150)
plt.show()

print("\nSaved:", output)
print("COMPARISON COMPLETED")
