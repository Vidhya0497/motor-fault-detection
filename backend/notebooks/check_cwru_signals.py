
import glob
import os
import scipy.io as sio
import numpy as np

FOLDERS = [
    "normal",
    "inner_race",
    "outer_race"
]

print("CORRECTED CWRU SIGNAL INSPECTION")
print("=" * 55)

successful = 0
failed = 0

for folder in FOLDERS:

    files = sorted(glob.glob(
        f"data/cwru/{folder}/*.mat"
    ))

    print(f"\nCONDITION: {folder}")
    print("Files found:", len(files))

    for file_path in files:

        try:
            data = sio.loadmat(file_path)

            # Get file number, e.g. 99 from 99.mat
            file_number = os.path.splitext(
                os.path.basename(file_path)
            )[0]

            expected_key = (
                f"X{file_number.zfill(3)}_DE_time"
            )

            if expected_key not in data:
                raise ValueError(
                    f"Expected signal {expected_key} not found"
                )

            signal = np.asarray(
                data[expected_key],
                dtype=np.float64
            ).flatten()

            if len(signal) == 0:
                raise ValueError("Empty vibration signal")

            print("\nFile:", os.path.basename(file_path))
            print("Correct signal:", expected_key)
            print("Samples:", len(signal))
            print("Minimum:", round(float(np.min(signal)), 4))
            print("Maximum:", round(float(np.max(signal)), 4))
            print("Mean:", round(float(np.mean(signal)), 4))
            print("Standard deviation:", round(float(np.std(signal)), 4))

            successful += 1

        except Exception as error:
            print("\nFAILED:", file_path)
            print("Reason:", error)
            failed += 1

print("\n" + "=" * 55)
print("CORRECTED INSPECTION COMPLETED")
print("Successful files:", successful)
print("Failed files:", failed)
