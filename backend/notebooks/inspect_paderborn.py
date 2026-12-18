
import glob
import scipy.io as sio
import numpy as np

files = glob.glob(
    "data/paderborn/raw/K001/**/*.mat",
    recursive=True
)

if not files:
    raise FileNotFoundError("No Paderborn MAT files found")

file_path = files[0]
data = sio.loadmat(file_path)

main_key = [k for k in data if not k.startswith("__")][0]
main = data[main_key][0, 0]

def unwrap(value):
    while (
        isinstance(value, np.ndarray)
        and value.size == 1
        and value.dtype == object
    ):
        value = value.item()
    return value

print("FILE:", file_path)

for group in ["X", "Y"]:

    print("\n==========", group, "==========")

    channel = main[group][0, 0]

    for field in channel.dtype.names:

        value = unwrap(channel[field])

        print("\nField:", field)

        if field == "Data":
            print("Shape:", getattr(value, "shape", "N/A"))
            print("Data type:", getattr(value, "dtype", "N/A"))

            if isinstance(value, np.ndarray):
                print("First 10 values:", value.flatten()[:10])

        else:
            if isinstance(value, np.ndarray):
                print("Shape:", value.shape)
                print("Value:", repr(value)[:300])
            else:
                print("Value:", repr(value)[:300])
