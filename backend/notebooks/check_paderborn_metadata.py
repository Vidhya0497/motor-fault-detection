
import os
import scipy.io as sio
import numpy as np

files = [
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_17.mat",
    "data/paderborn/raw/K001/K001/N15_M07_F04_K001_2.mat",
    "data/paderborn/raw/KA01/KA01/N15_M07_F04_KA01_16.mat",
    "data/paderborn/raw/KA01/KA01/N15_M07_F10_KA01_15.mat"
]

keywords = [
    "sample", "sampling", "frequency", "freq",
    "raster", "rate", "acquisition", "channel",
    "measurement", "time"
]

def inspect_object(obj, path="", depth=0):
    if depth > 6:
        return

    if isinstance(obj, dict):
        for key, value in obj.items():
            key_text = str(key)
            new_path = f"{path}/{key_text}"

            if any(word in key_text.lower() for word in keywords):
                if isinstance(value, (str, int, float, np.number)):
                    print(new_path, ":", value)
                elif isinstance(value, np.ndarray) and value.size <= 10:
                    print(new_path, ":", value)

            if isinstance(value, dict):
                inspect_object(value, new_path, depth + 1)

            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    inspect_object(item, f"{new_path}[{i}]", depth + 1)

print("PADERBORN ORIGINAL METADATA INSPECTION")
print("=" * 65)

for file_path in files:
    print("\nFILE:", os.path.basename(file_path))
    print("-" * 60)

    data = sio.loadmat(file_path, simplify_cells=True)

    main_key = next(
        key for key in data if not key.startswith("__")
    )

    main = data[main_key]

    print("Main structure fields:", list(main.keys()))

    for section in ["Info", "Description"]:
        if section in main:
            print(f"\n{section} metadata:")
            inspect_object(main[section], section)

print("\nMETADATA INSPECTION COMPLETED")
