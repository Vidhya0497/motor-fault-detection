
from pathlib import Path
from scipy.io import loadmat
import numpy as np

file_path = Path(
    "data/paderborn/raw/K002/K002/N09_M07_F10_K002_1.mat"
)

mat = loadmat(file_path, simplify_cells=True)

main_keys = [k for k in mat if not k.startswith("__")]
main = mat[main_keys[0]]

print("MAIN KEYS:")
print(main.keys())

print("\nVIBRATION CHANNEL:")
channels = main["Y"]

if isinstance(channels, dict):
    channels = [channels]

for channel in channels:
    if isinstance(channel, dict) and channel.get("Name") == "vibration_1":
        print("Name:", channel.get("Name"))
        print("XIndex:", channel.get("XIndex"))
        print("Data type:", type(channel.get("Data")))
        print("Data shape:", np.asarray(channel.get("Data")).shape)

print("\nTIME AXIS STRUCTURE:")
time_axes = main["X"]

print("X type:", type(time_axes))

if isinstance(time_axes, dict):
    print("X keys:", time_axes.keys())

    for key, value in time_axes.items():
        print(f"\nKey: {key}")
        print("Type:", type(value))
        if isinstance(value, dict):
            print("Nested keys:", value.keys())
            for nested_key, nested_value in value.items():
                print(
                    nested_key,
                    type(nested_value),
                    np.asarray(nested_value).shape
                )
        else:
            print("Shape:", np.asarray(value).shape)

elif isinstance(time_axes, (list, tuple)):
    print("Number of X entries:", len(time_axes))

    for i, value in enumerate(time_axes):
        print(f"\nX[{i}] type:", type(value))

        if isinstance(value, dict):
            print("Keys:", value.keys())

            for key, nested_value in value.items():
                print(
                    key,
                    type(nested_value),
                    np.asarray(nested_value).shape
                )
        else:
            print("Shape:", np.asarray(value).shape)
