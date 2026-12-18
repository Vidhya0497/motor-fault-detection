
import scipy.io
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "paderborn" / "raw"

groups = ["K002", "K003", "KA03", "KI03"]

print("\nPADERBORN VIBRATION TIME-AXIS INSPECTION")
print("=" * 70)

for group in groups:

    files = sorted((RAW / group).rglob("*.mat"))

    print(f"\nGROUP: {group}")
    print("-" * 55)

    if not files:
        print("ERROR: No MAT files found")
        continue

    file_path = files[0]

    data = scipy.io.loadmat(
        file_path,
        simplify_cells=True
    )

    main_keys = [k for k in data if not k.startswith("__")]
    main = data[main_keys[0]]

    y_data = main["Y"]
    x_data = main["X"]

    if not isinstance(y_data, list):
        y_data = [y_data]

    if not isinstance(x_data, list):
        x_data = [x_data]

    vibration = None
    x_index = None

    for item in y_data:
        if isinstance(item, dict) and item.get("Name") == "vibration_1":
            vibration = np.asarray(item["Data"]).flatten()
            x_index = int(item["XIndex"])
            break

    if vibration is None:
        print("ERROR: vibration_1 not found")
        continue

    print("File:", file_path.name)
    print("Vibration samples:", len(vibration))
    print("Vibration XIndex:", x_index)

    # MATLAB XIndex is 1-based; convert to Python index
    time_index = x_index - 1

    if time_index < 0 or time_index >= len(x_data):
        print("ERROR: Invalid XIndex")
        continue

    time_item = x_data[time_index]

    if isinstance(time_item, dict):
        time_axis = np.asarray(
            time_item["Data"]
        ).flatten()
        raster = time_item.get("Raster", "Unknown")
    else:
        time_axis = np.asarray(time_item).flatten()
        raster = "Unknown"

    print("Time-axis raster:", raster)
    print("Time-axis samples:", len(time_axis))

    if len(time_axis) < 2:
        print("ERROR: Insufficient time-axis samples")
        continue

    print(
        "Vibration/time lengths match:",
        len(vibration) == len(time_axis)
    )

    dt = np.diff(time_axis)

    print("Mean time interval:", np.mean(dt))
    print("Estimated sampling rate:", 1.0 / np.mean(dt))
    print("Minimum interval:", np.min(dt))
    print("Maximum interval:", np.max(dt))
    print("Duration:", time_axis[-1] - time_axis[0])

print("\nINSPECTION COMPLETED")
