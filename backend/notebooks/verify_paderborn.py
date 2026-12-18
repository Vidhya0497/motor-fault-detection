
import numpy as np
import os

path = "data/paderborn/processed/paderborn_windows.npz"

print("CHECKING SAVED PADERBORN DATASET")
print("=" * 45)

if not os.path.exists(path):
    raise FileNotFoundError(path)

data = np.load(path)

X = data["X"]
y = data["y"]
conditions = data["conditions"]
recording_ids = data["recording_ids"]
label_names = data["label_names"]

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)
print("Conditions shape:", conditions.shape)
print("Recording IDs:", len(np.unique(recording_ids)))

print("\nLABEL NAMES:")
print(label_names)

print("\nCLASS COUNTS:")

for label, name in enumerate(label_names):
    print(name, ":", np.sum(y == label))

print("\nSIGNAL CHECK:")
print("Minimum:", np.min(X))
print("Maximum:", np.max(X))
print("Mean:", np.mean(X))
print("Standard deviation:", np.std(X))

print("\nMissing values:", np.isnan(X).sum())
print("Infinite values:", np.isinf(X).sum())

print("\nVERIFICATION COMPLETED")
