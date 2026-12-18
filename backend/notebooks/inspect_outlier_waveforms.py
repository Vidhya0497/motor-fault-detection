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
margin = 500

regions = []

for file_path in files:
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
    short_indices = np.where(dt < short_threshold)[0]

    # Group consecutive short intervals
    runs = []

    if len(short_indices):
        start = previous = short_indices[0]

        for idx in short_indices[1:]:
            if idx != previous + 1:
                runs.append((start, previous))
                start = idx
            previous = idx

        runs.append((start, previous))

    for start, end in runs:
        left = max(0, start - margin)
        right = min(len(vibration) - 1, end + margin)

        regions.append({
            "name": os.path.basename(file_path),
            "vibration": vibration,
            "time": time_axis,
            "dt": dt,
            "start": start,
            "end": end,
            "left": left,
            "right": right
        })

print("WAVEFORM INVESTIGATION")
print("=" * 65)

fig, axes = plt.subplots(
    len(regions), 2,
    figsize=(15, max(4, len(regions) * 3.2)),
    squeeze=False
)

for i, region in enumerate(regions):
    name = region["name"]
    x = region["vibration"]
    t = region["time"]
    dt = region["dt"]

    left = region["left"]
    right = region["right"]
    start = region["start"]
    end = region["end"]

    indices = np.arange(left, right + 1)
    interval_indices = np.arange(left, right)

    axes[i, 0].plot(indices, x[left:right + 1], linewidth=0.5)
    axes[i, 0].axvspan(start, end, alpha=0.2)
    axes[i, 0].set_title(name + " - vibration waveform")
    axes[i, 0].set_ylabel("Amplitude")
    axes[i, 0].set_xlabel("Sample index")

    axes[i, 1].plot(
        interval_indices,
        dt[left:right] * 1e6,
        linewidth=0.6
    )
    axes[i, 1].axhline(
        nominal_dt * 1e6,
        linestyle="--",
        label="Nominal 64 kHz interval"
    )
    axes[i, 1].axvspan(start, end, alpha=0.2)
    axes[i, 1].set_title("Time intervals around anomaly")
    axes[i, 1].set_ylabel("Microseconds")
    axes[i, 1].set_xlabel("Sample index")
    axes[i, 1].legend()

    normal_start = max(0, left - 1000)
    normal_end = max(normal_start + 1, left)

    print("\nFILE:", name)
    print("Anomalous sample range:", start, "to", end)
    print("Anomalous signal min/max:",
          np.min(x[start:end + 1]),
          np.max(x[start:end + 1]))
    print("Anomalous signal standard deviation:",
          np.std(x[start:end + 1]))
    print("Nearby preceding signal standard deviation:",
          np.std(x[normal_start:normal_end]))

plt.tight_layout()

output_path = (
    "data/paderborn/processed/outlier_waveform_inspection.png"
)

plt.savefig(output_path, dpi=150)
plt.show()

print("\nPlot saved to:", output_path)
print("WAVEFORM INVESTIGATION COMPLETED")