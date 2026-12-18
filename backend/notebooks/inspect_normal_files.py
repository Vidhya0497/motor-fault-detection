
import scipy.io as sio
import os

files = [
    "data/cwru/normal/97.mat",
    "data/cwru/normal/98.mat",
    "data/cwru/normal/99.mat",
    "data/cwru/normal/100.mat"
]

for file_path in files:

    print("\n" + "=" * 45)
    print("FILE:", os.path.basename(file_path))

    data = sio.loadmat(file_path)

    print("MATLAB variables:")

    for key, value in data.items():

        if not key.startswith("__"):
            print(key, "Shape:", getattr(value, "shape", None))
