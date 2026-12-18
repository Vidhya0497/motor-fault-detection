import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

files = [
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_17.mat",
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_2.mat",
    "data/paderborn/raw/KA01/KA01/N15_M07_F04_KA01_16.mat",
    "data/paderborn/raw/KA01/KA01/N15_M07_F10_KA01_15.mat"
]

nominal_dt = 1 / 64000
short_threshold = nominal_dt * 0.8

fig, axes = plt.subplots(4, 1, figsize=(14, 12))

print("SHORT INTERVAL LOCATION ANALYSIS")
print("=" * 65)

for i, file_path in enumerate(files):

    data = sio.loadmat(file_path, simplify_cells=True)
    main_key = next(k for k in data if not k.startswith("__"))
    main = data[main_key]

    channel = next(
        ch for ch in main["Y"]
        if ch["Name"] == "vibration_1"
    )

    vibration = np.asarray(
        channel["Data"], dtype=np.float64
    ).flatten()

    x_index = int(channel["XIndex"])

    time_axis = np.asarray(
        main["X"][x_index - 1]["Data"],
        dtype=np.float64
    ).flatten()

    dt = np.diff(time_axis)

    # Find intervals substantially shorter than nominal
    short_indices = np.where(dt < short_threshold)[0]

    # Group consecutive short intervals
    runs = []

    if len(short_indices) > 0:
        start = short_indices[0]
        previous = short_indices[0]

        for idx in short_indices[1:]:
            if idx == previous + 1:
                previous = idx
            else:
                runs.append((start, previous))
                start = idx
                previous = idx

        runs.append((start, previous))

    print("\nFILE:", os.path.basename(file_path))
    print("-" * 55)
    print("Short intervals:", len(short_indices))
    print("Continuous short-interval sections:", len(runs))

    for start, end in runs:
        print(
            f"Indices {start} to {end} | "
            f"Intervals: {end - start + 1} | "
            f"Time: {time_axis[start]:.6f} to "
            f"{time_axis[end + 1]:.6f} seconds"
        )

    # Plot interval values against sample index
    axes[i].plot(np.arange(len(dt)), dt * 1e6, linewidth=0.5)
    axes[i].axhline(
        nominal_dt * 1e6,
        linestyle="--",
        label="Nominal 64 kHz interval"
    )
    axes[i].set_title(os.path.basename(file_path))
    axes[i].set_ylabel("Interval (microseconds)")
    axes[i].legend()

axes[-1].set_xlabel("Sample interval index")

plt.tight_layout()

output_path = "data/paderborn/processed/outlier_interval_plot.png"
plt.savefig(output_path, dpi=150)
plt.show()

print("\nPlot saved to:", output_path)
print("\nANALYSIS COMPLETED")